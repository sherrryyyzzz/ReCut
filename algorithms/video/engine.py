"""Local video ingest, sampling, shot detection and source-quality recutting.

Times are seconds, with end points exclusive. Source material is never modified.
"""
from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import cv2
import imageio_ffmpeg
import numpy as np
from algorithms.detection.reid import BodyIndex
from algorithms.detection.tracking import PersonTracker
from algorithms.optimization.visual_sync import VisualSampler
from algorithms.optimization.angles import CameraView
from algorithms.video import _mosaic_styles


ROOT = Path(__file__).resolve().parents[2]
TEMP = ROOT / "cache" / "temp" / "video"
_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_FORMATS = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,flv,asf,mxf"
_NO_META = ["-map_metadata", "-1", "-map_chapters", "-1", "-sn", "-dn"]
_H264 = ["-c:v", "libx264", "-threads:v", "2", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
_AAC = ["-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2"]
THUMBNAIL_INTERVAL = 0.5
MAX_SHOT_SECONDS = 8.0


def _local(path) -> Path:
    path = Path(path)
    if str(path).startswith(("\\\\", "//")):
        raise ValueError("视频仅支持项目目录内的本地文件")
    path = path.resolve()
    if not path.is_relative_to(ROOT) or ":" in str(path.relative_to(ROOT)):
        raise ValueError("文件路径超出项目目录")
    return path


def _base():
    binary = _local(imageio_ffmpeg.get_ffmpeg_exe())
    return [str(binary), "-hide_banner", "-nostdin", "-y", "-filter_threads", "2"]


def _input(source, *opts):
    return [
        "-threads", "2", "-protocol_whitelist", "file", "-format_whitelist", _FORMATS,
        *opts, "-i", str(source),
    ]


def _child_env():
    TEMP.mkdir(exist_ok=True, parents=True)
    env = {**os.environ, "TEMP": str(TEMP), "TMP": str(TEMP), "TMPDIR": str(TEMP)}
    env.pop("FFREPORT", None)
    return env


@dataclass(frozen=True)
class _Media:
    width: int
    height: int
    duration: float
    audio: bool


def _probe(source: Path) -> _Media:
    if not source.is_file():
        raise ValueError("找不到原始视频文件")
    args = [*_base(), "-loglevel", "info", *_input(source), "-map", "0:V:0",
            "-t", "0.01", "-c", "copy", "-f", "null", "-"]
    p = subprocess.run(args, capture_output=True, cwd=ROOT, env=_child_env(),
                       creationflags=_FLAGS, timeout=45)
    info = p.stderr.decode("utf-8", errors="replace").partition("Output #")[0]
    video = next((s for s in info.splitlines() if "Stream #" in s and "Video:" in s
                  and "attached pic" not in s), "")
    dim = re.search(r",\s+(\d+)x(\d+)(?=\s|,|$)", video)
    if p.returncode or dim is None:
        raise ValueError("无法读取视频，请检查文件是否完整，或转换为常规 MP4 后导入")
    w, h = map(int, dim.groups())
    rot = re.search(r"rotation of ([-.\d]+) degrees", info)
    if rot and round(float(rot[1]) / 90) % 2:
        w, h = h, w
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info)
    secs = int(dur[1]) * 3600 + int(dur[2]) * 60 + float(dur[3]) if dur else 0
    audio = bool(re.search(r"Stream #0:\d+[^\n]*: Audio:", info))
    return _Media(w, h, secs, audio)


def _run(args, update, duration):
    """Consume FFmpeg progress as it arrives and keep errors in project-local temp."""
    env = _child_env()
    cmd = [*_base(), "-loglevel", "error", "-nostats", "-progress", "pipe:1", *args]
    with tempfile.TemporaryFile(dir=TEMP) as err:
        with subprocess.Popen(cmd, cwd=ROOT, env=env, creationflags=_FLAGS,
                              stdout=subprocess.PIPE, stderr=err) as proc:
            try:
                for line in proc.stdout:
                    if line.startswith(b"out_time_us=") and duration:
                        val = line.split(b"=", 1)[1].strip()
                        if val.isdigit():
                            update(min(float(val) / 1e6 / duration, 0.99))
            except BaseException:
                proc.kill()
                raise
        if proc.returncode:
            err.seek(0)
            msg = err.read(750).decode("utf-8", errors="replace").strip()
            raise RuntimeError("视频处理失败 " + (msg or str(proc.returncode)))


def _proxy(src, target, media, progress):
    # Preserve source timing, including variable frame rate. Do not copy input metadata.
    scale = ("scale='min(640,iw)':'min(640,ih)':force_original_aspect_ratio=decrease:"
             "force_divisible_by=2:flags=bicubic,setsar=1")
    with tempfile.TemporaryDirectory(dir=TEMP) as d:
        temp = Path(d) / "view.mp4"
        args = [*_input(src), "-map", "0:V:0", *_NO_META, "-vf", scale, "-fps_mode",
                "passthrough", *_H264, "-crf", "23", "-g", "45"]
        if media.audio:
            # Do not let encoder buffering add an arbitrary silent tail to
            # the signal used for sync. Never truncate video to a duration tag.
            pad = f"apad=whole_dur={media.duration:.6f}" if media.duration > 0 else "apad"
            args += ["-map", "0:a:0", *_AAC, "-af", "aresample=async=1:first_pts=0,"+pad]
            if not media.duration:
                args += ["-shortest"]
        args += ["-movflags", "+faststart", str(temp)]
        _run(args, lambda q: progress(0.34 * q, "生成轻量预览"), media.duration)
        temp.replace(target)


def _signature(frame):
    small = cv2.resize(frame, (80, 45), interpolation=cv2.INTER_AREA)
    # A square-root histogram gives Bhattacharyya similarity via the dot product.
    hist = cv2.calcHist([small], [0, 1, 2], None, [5, 5, 5], [0, 256] * 3)
    return small, np.sqrt(hist.reshape(-1) / (80 * 45))


def _cut(previous, current):
    a, ha = previous
    b, hb = current
    pixels = cv2.absdiff(a, b)
    diff = cv2.mean(pixels)
    delta = sum(diff[:3]) / (3 * 255)
    if delta <= .095:
        return False
    strong = delta > .33 or ha @ hb < .57
    changed = pixels.max(axis=2) > 28
    if not strong and (delta < .105 or changed.mean() < .54):
        return False

    # A textured central patch can survive a pan or an exposure jump. Search
    # only on candidate cuts. A flat template gives spurious perfect matches.
    ga, gb = (cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for v in (a, b))
    mx, my = 14, 8
    patch = gb[my:-my, mx:-mx]
    if patch.std() >= 12:
        matches = cv2.matchTemplate(ga, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(matches)
        if score > .94:
            # A static inset or graphic can also match. Check that the same
            # translation explains the rest of the overlapping image.
            dx, dy = x - mx, y - my
            h, w = ga.shape
            left = a[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
            right = b[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
            if cv2.matchTemplate(left, right, cv2.TM_CCOEFF_NORMED)[0, 0] > .90:
                return False
    if strong or cv2.matchTemplate(ga, gb, cv2.TM_CCOEFF_NORMED)[0, 0] < .69:
        return True

    # Similar head-and-shoulder compositions can have correlated luminance.
    # Require distributed changes and both disappearing and entering edges.
    # Dilation tolerates single-pixel jitter at the signature's resolution.
    coverage = cv2.resize(changed.astype(np.float32), (5, 3), interpolation=cv2.INTER_AREA)
    if (coverage > .25).mean() < .75:
        return False
    ea, eb = (cv2.Canny(g, 48, 100) for g in (ga, gb))
    for src, dst in ((ea, eb), (eb, ea)):
        count = cv2.countNonZero(src)
        shared = cv2.countNonZero(cv2.bitwise_and(src, cv2.dilate(dst, None)))
        if count < 40 or shared > .75 * count:
            return False
    return True


def boundary_rgb(frame):
    """Small spatial samples for comparing the two actual sides of a cut."""
    return cv2.resize(frame, (8, 6), interpolation=cv2.INTER_AREA)[:, :, ::-1].flatten().tolist()


def _observe(shot, tracker, frame, timestamp):
    """Keep model observations and supported optical-flow positions, never extrapolate a gap."""
    t = max(0., round(timestamp - shot["start"], 6))
    boxes = tracker.step(frame, t)
    stats = shot["tracking"]
    stats["frames"] += 1
    for pid in tracker.detected | boxes.keys():
        if pid not in shot["people"]:
            shot["people"].append(pid)
    for pid, box in boxes.items():
        direct = pid in tracker.detected
        stats["direct" if direct else "flow"] += 1
        points = shot["tracks"].setdefault(pid, [])
        spans = shot["support"].setdefault(pid, [])
        if not spans or spans[-1][1] is not None:
            spans.append([t,None])
            if t>.05:
                shot["incomplete"][pid] = True
        # Save up to about ten positions per second plus detector updates.
        if direct or not points or t == spans[-1][0] or t - points[-1][0] >= .095:
            points.append([t, *(round(float(x),6) for x in box)])
            if direct:
                shot["observed"].setdefault(pid, []).append(t)
    # Gaps here are intervals of unsupported tracking, not negative detections.
    for pid in shot["tracks"]:
        if pid not in boxes:
            shot["incomplete"][pid] = True
            if shot["support"][pid][-1][1] is None:
                shot["support"][pid][-1][1]=t
    return boxes


class _BodyPipeline:
    """Keep one ordered body tracker a few frames behind face recognition."""
    LIMIT = 8  # Including the active call. At most 9.4 MiB of 640x640 BGR copies.

    def __init__(self, bodies):
        self._index = bodies
        self._pool = None
        self._tasks = deque()
        self._stop = Event()

    def start(self, face_index):
        if (face_index is None or type(self._index) is not BodyIndex
                or os.environ.get("RECUT_SERIAL_SCAN") == "1"):
            return
        try:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="recut-body")
            # Threads are created lazily. Fall back only before the first observation.
            self._pool.submit(self._stop.is_set).result()
        except (OSError, RuntimeError):
            self.close()

    def _run(self, *args):
        if self._stop.is_set():
            return
        try:
            self._index.observe(*args)
        except BaseException:
            self._stop.set()  # Never advance a partially updated tracker.
            raise

    def observe(self, shot, frame, timestamp, boxes, detected, reset):
        if self._pool is None:
            self._index.observe(shot, frame, timestamp, boxes, detected, reset)
            return
        # BodyIndex keeps the real shot by identity. Until drain(), it reads only
        # start and owns tracking.body_direct/body_flow. Snapshot all frame inputs.
        self._tasks.append(self._pool.submit(
            self._run, shot, frame.copy(), timestamp,
            {key: box[:] for key, box in boxes.items()}, set(detected), reset))
        while self._tasks and (len(self._tasks) >= self.LIMIT or self._tasks[0].done()):
            self._tasks.popleft().result()

    def drain(self):
        while self._tasks:
            self._tasks.popleft().result()

    def close(self):
        self._stop.set()
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        self._tasks.clear()


def _scan(proxy: Path, project: Path, vid, face_index, progress, *, windows=(), sampler=None, bodies=None):
    cap = cv2.VideoCapture(str(proxy), cv2.CAP_FFMPEG)
    shots = []
    pending = None
    previous = None
    last = -1.0
    cursor = 0
    tracker = None
    body_pass = _BodyPipeline(bodies)
    try:
        if not cap.isOpened():
            raise RuntimeError("无法打开视频预览")
        body_pass.start(face_index)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        number = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(timestamp) or timestamp <= last:
                timestamp = max(number / fps, last + 1 / fps)
            if number == 0:
                timestamp = 0.0
            if sampler is not None:
                sampler.add(frame, timestamp)
            # A few milliseconds of sub-frame audio estimation error must
            # not push every synchronized camera cut a full frame late.
            boundary = timestamp+min(.020, .5/fps)
            while cursor < len(windows) and boundary >= windows[cursor]["end"] - 1e-6:
                cursor += 1
            window = (windows[cursor] if cursor < len(windows)
                      and boundary >= windows[cursor]["start"] - 1e-6 else None)
            group = window["origin"] if window else None
            signature = _signature(frame)
            age = timestamp - pending["start"] if pending else 0
            cut = previous is not None and age >= 0.25 and _cut(previous, signature)
            # A synchronized window is one alternative. Internal cuts reset
            # geometry but keep the union of everyone seen within the window.
            split = (pending is None or group != pending.get("paired")
                     or (not window and (cut or age >= MAX_SHOT_SECONDS)))
            if split or cut:
                body_pass.drain()
                tracker = PersonTracker(face_index) if face_index is not None else None
            if split:
                if pending:
                    shots.append(_close(pending, timestamp, project))
                pending = {
                    "id": f"{vid}_s{len(shots) + 1}", "video": vid,
                    "start": round(timestamp, 6), "people": [],
                    "tracks": {}, "head": boundary_rgb(signature[0]),
                    "observed": {}, "incomplete": {}, "support": {},
                    "tracking": {"frames":0, "direct":0, "flow":0},
                    "feature": np.zeros_like(signature[1]),
                    "cut": "start" if not shots else "hard" if cut else "interval",
                    "_next": timestamp, "_quality": -1.0, "_view": CameraView(),
                }
                if window:
                    pending.update(paired=group, cut="sync", sync=window["sync"])
            pending["_last"] = signature[0]
            face_boxes = {}
            if tracker is not None:
                face_boxes = _observe(pending, tracker, frame, timestamp)
            elif bodies is not None:
                pending["tracking"]["frames"] += 1
            if bodies is not None:
                body_pass.observe(pending, frame, timestamp, face_boxes,
                                  tracker.detected if tracker is not None else set(), split or cut)
            pending["_view"].add(frame, timestamp, face_boxes, cut and not split)
            if timestamp + 1e-6 >= pending["_next"]:
                pending["feature"] += signature[1]
                # Prefer high contrast imagery to fades or dark transition frames.
                quality = float(signature[0].std())
                if quality > pending["_quality"]:
                    pending["_thumb"] = frame.copy()
                    pending["_quality"] = quality
                pending["_next"] += THUMBNAIL_INTERVAL
                if pending["_next"] <= timestamp:
                    pending["_next"] = timestamp + THUMBNAIL_INTERVAL
            if number % 15 == 0:
                f = min(number / max(frames, 1), 0.99)
                task = "追踪全身与人脸" if bodies is not None else "逐帧分析画面"
                progress(0.44 + 0.55 * f, f"{task} · {int(timestamp)} 秒")
            number += 1
            last = timestamp
            previous = signature
        body_pass.drain()
        if not pending:
            raise ValueError("视频中没有可读取的画面")
        if frames > number + 1:
            raise ValueError("预览视频解码不完整，请检查源文件")
        end = max(last + 1 / fps, number / fps)
        shots.append(_close(pending, end, project))
    finally:
        try:
            body_pass.close()
        finally:
            cap.release()
    return shots


def _close(shot, end, project: Path):
    shot["end"] = round(end, 6)
    shot["tail"] = boundary_rgb(shot.pop("_last"))
    shot["view"] = shot.pop("_view").result()
    relative = "thumbs/" + shot["id"] + ".jpg"
    frame = shot.pop("_thumb")
    ratio = min(1.0, 360 / max(frame.shape[:2]))
    thumb = cv2.resize(frame, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("镜头缩略图生成失败")
    _local(project / relative).write_bytes(data.tobytes())
    shot["thumb"] = relative
    vec = shot["feature"]
    shot["feature"] = [round(float(x), 5) for x in vec / np.linalg.norm(vec)]
    shot.pop("_quality")
    shot.pop("_next")
    return shot


def _visual_pass(proxy, sampler):
    """Obtain the alternate camera clock before choosing its shot boundaries."""
    cap = cv2.VideoCapture(str(proxy), cv2.CAP_FFMPEG)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.
        n, last = 0, -1.
        while True:
            ok, frame = cap.read()
            if not ok:break
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(ts) or ts <= last:
                ts = max(n/fps, last+1/fps)
            last = ts if n else 0.
            sampler.add(frame, last)
            n += 1
        return max(n/fps,last+1/fps)
    finally:
        cap.release()


def _continuous_take(proxy):
    """Keep the reference encoder across edits. A brief occluder may look
    like a cut, so compare the surroundings on either side of it as well.
    """
    cap = cv2.VideoCapture(str(proxy), cv2.CAP_FFMPEG)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not 12 <= fps <= 60 or not 1 <= count <= fps*60+1:
            return False
        previous, event, thumbs = None, None, []
        for i in range(round(count)):
            ok, frame = cap.read()
            if not ok:
                return False
            current = _signature(frame)
            if previous and _cut(previous, current):
                if event is None:
                    event = i
                elif i-event > .25*fps:
                    return False
            thumbs.append(cv2.resize(frame, (48, 27), interpolation=cv2.INTER_AREA))
            previous = current
        if cap.grab():
            return False
        if event is None:
            return True
        left, right = event-round(.6*fps), event+round(.8*fps)
        if left < 0 or right >= len(thumbs):
            return False
        diff = cv2.absdiff(thumbs[left], thumbs[right])
        return diff.mean() <= 40 and np.median(diff) <= 30
    except (cv2.error, OSError, ValueError):
        return False
    finally:
        cap.release()


def analyze(source: Path, project_dir: Path, vid: str, face_index, progress, *,
            signals=None, match=None, bodies=None) -> dict:
    """Analyze one camera. Signatures stay in memory only for the duration of import."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", vid):
        raise ValueError("素材编号无效")
    src, project = _local(source), _local(project_dir)
    target = _local(project / "proxy" / f"{vid}.mp4")
    if src == target:
        raise ValueError("预览与原片不能使用相同路径")
    target.parent.mkdir(parents=True, exist_ok=True)
    _local(project / "thumbs").mkdir(parents=True, exist_ok=True)
    progress(0, "读取视频信息")
    media = _probe(src)
    _proxy(src, target, media, progress)
    from algorithms.detection.faces import FaceIndex
    if (isinstance(face_index, FaceIndex) and face_index.single_source
            and 0 < media.duration <= 60 and _continuous_take(target)):
        face_index.accelerate_continuous_take()
    sampler = VisualSampler() if signals is not None else None
    windows = ()
    if sampler is not None:
        from algorithms.video.audio_sync import audio_signature
        progress(.35,"提取机位同步特征")
        signals["audio"] = audio_signature(target) if media.audio else None
        if signals["audio"] and media.duration <= 180:
            signals["audio_proxy"] = target
        if match is not None:
            duration = _visual_pass(target, sampler)
            signals["visual"] = sampler.signature()
            progress(.42,"对齐主片与备用机位")
            if media.audio and 0 < media.duration-duration <= .041:
                duration = media.duration
            windows = match(signals, duration)
            sampler = None
    shots = _scan(target, project, vid, face_index, progress, windows=windows, sampler=sampler, bodies=bodies)
    if sampler is not None:
        signals["visual"] = sampler.signature()
    # Preserve a short audio tail, up to one 24/25 fps picture.
    if media.audio and 0 < media.duration-shots[-1]["end"] <= .041:
        shots[-1]["end"] = media.duration
    progress(1, "镜头分析完成")
    return {"duration": shots[-1]["end"], "width": media.width, "height": media.height,
            "audio": media.audio, "proxy": f"proxy/{vid}.mp4", "shots": shots}


@dataclass
class _Span:
    source: Path | None
    start: float
    end: float
    duration: float
    crop: dict | None = None
    mosaic: list | None = None
    mosaic_styles: list | None = None
    mosaic_widths: list | None = None
    mosaic_absent: list | None = None

    @property
    def length(self):
        return self.end - self.start

    @property
    def speed(self):
        return self.length / self.duration


def _append_span(track, span):
    """Join only uninterrupted source ranges running at the same speed."""
    if track:
        prev = track[-1]
        silence = prev.source is None and span.source is None
        continuous = (prev.source == span.source and prev.crop is None and span.crop is None
                      and prev.mosaic is None and span.mosaic is None
                      and abs(prev.end - span.start) < 1e-5
                      and math.isclose(prev.speed, span.speed, rel_tol=1e-5))
        if silence or continuous:
            prev.end = prev.end + span.length if silence else span.end
            prev.duration += span.duration
            return
    track.append(span)


def _assemble(clips, dest, mute=False):
    """Plan the picture and sound tracks independently, in timeline order."""
    media, video, audio = {}, [], []

    def read_span(data, duration=None):
        src = _local(data["source"])
        if src == dest:
            raise ValueError("不能覆盖原始素材")
        if src not in media:
            media[src] = _probe(src)
        lo, hi = float(data["start"]), float(data["end"])
        if not (math.isfinite(hi) and 0 <= lo < hi):
            raise ValueError("镜头时间范围无效")
        if media[src].duration and hi > media[src].duration + 0.25:
            raise ValueError("镜头时长超出源视频范围")
        target = float(data.get("duration", hi - lo)) if duration is None else duration
        if not (math.isfinite(target) and target > 0):
            raise ValueError("导出时长无效")
        return _Span(src, lo, hi, target)

    for clip in clips:
        shot = read_span(clip)
        shot.crop = clip.get("crop")
        if "mosaic" in clip:
            if shot.crop is not None:
                raise ValueError("同一镜头不能同时裁切和打码")
            shot.mosaic = _mosaic_paths(clip["mosaic"], shot.length)
        if "mosaic_styles" in clip:
            shot.mosaic_styles = _mosaic_styles.validate(clip["mosaic_styles"], len(shot.mosaic or []), _local)
        if "mosaic_widths" in clip:
            shot.mosaic_widths = _mosaic_styles.validate_widths(
                clip["mosaic_widths"], len(shot.mosaic or []), shot.length)
        if "mosaic_absent" in clip:
            shot.mosaic_absent = _mosaic_styles.validate_absent(
                clip["mosaic_absent"], len(shot.mosaic or []), shot.length)
        if not mute:
            original = clip.get("audio", clip)
            sound = read_span(original, shot.duration) if original is not None else None
            if sound is None or not media[sound.source].audio:
                sound = _Span(None, 0, shot.duration, shot.duration)
            _append_span(audio, sound)
        _append_span(video, shot)
    if not video:
        raise ValueError("没有可导出的镜头")
    if not any(segment.source for segment in audio):
        audio.clear()
    return media, video, _join_shared_audio(audio, media)


def _audio_digest(source):
    """Identify exactly equal, time-aligned PCM, including any leading silence.

    This is only a render optimization. Approximate sync evidence cannot prove
    that microphones, voices or existing redactions are interchangeable.
    No decoded samples or digests are retained between exports.
    """
    args = [*_base(), "-loglevel", "error", "-xerror", *_input(source),
            "-map", "0:a:0", "-vn", *_NO_META,
            "-af", f"aresample={_SAMPLE_RATE}:async=1:first_pts=0",
            "-ar", str(_SAMPLE_RATE), "-ac", "2", "-c:a", "pcm_s16le",
            "-f", "hash", "-hash", "sha256", "pipe:1"]
    try:
        result = subprocess.run(args, cwd=ROOT, env=_child_env(), capture_output=True,
                                creationflags=_FLAGS, timeout=45)
    except (OSError, subprocess.TimeoutExpired):
        return None
    digest = result.stdout.strip()
    if not result.returncode and re.fullmatch(rb"SHA256=[0-9a-f]{64}", digest):
        return digest
    return None


def _join_shared_audio(track, media):
    """Keep one continuous recording across camera edits with the same mix."""
    fingerprints = {}

    def signature(source):
        if source not in fingerprints:
            fingerprints[source] = _audio_digest(source)
        return fingerprints[source]

    out = []
    for item in track:
        left = out[-1] if out else None
        if (left and left.source and item.source and left.source != item.source
                and round(left.end * _SAMPLE_RATE) == round(item.start * _SAMPLE_RATE)
                and math.isclose(left.speed, item.speed, rel_tol=1e-5)
                and item.end <= media[left.source].duration
                and (key := signature(left.source)) and key == signature(item.source)):
            left.end = item.end
            left.duration += item.duration
        else:
            _append_span(out, item)
    return out


def _crop_filter(crop, media):
    """Build a bounded piecewise-linear motion path in the source clock."""
    if crop is None:
        return ""
    size = float(crop["size"])
    if not (0 < size <= 1 and min(media.width, media.height) * size >= 2):
        raise ValueError("裁切尺寸无效")
    points = []
    for raw in crop["points"]:
        t, x, y = map(float, raw)
        if not (math.isfinite(t) and t >= 0 and -1e-5 <= x <= 1.00001 - size
                and -1e-5 <= y <= 1.00001 - size):
            raise ValueError("裁切位置超出画面")
        if points and t <= points[-1][0]:
            raise ValueError("裁切关键帧时间必须严格递增")
        points.append((t, max(0, min(1 - size, x)), max(0, min(1 - size, y))))
    if not points:
        raise ValueError("缺少裁切关键帧")

    def path(axis, lo, hi):
        # Balanced branches keep expression depth logarithmic for dense paths.
        a, b = points[lo], points[hi]
        if hi == lo or (hi == lo + 1 and a[axis] == b[axis]):
            return f"{a[axis]:.12g}"
        if hi == lo + 1:
            return (f"({a[axis]:.12g}+({b[axis] - a[axis]:.12g})*"
                    f"clip((t-{a[0]:.12g})/{b[0] - a[0]:.12g},0,1))")
        mid = (lo + hi) // 2
        return (f"if(lt(t,{points[mid][0]:.12g}),"
                f"{path(axis, lo, mid)},{path(axis, mid, hi)})")

    x = path(1, 0, len(points) - 1)
    y = path(2, 0, len(points) - 1)
    return (f"crop=w=trunc(iw*{size:.12g}/2)*2:h=trunc(ih*{size:.12g}/2)*2:"
            f"x='round(iw*{x})':y='round(ih*{y})':exact=1,")


def _mosaic_paths(paths, length):
    """Validate source-relative paths before any video or audio can be joined."""
    if not isinstance(paths, (list, tuple)) or not paths:
        raise ValueError("缺少打码轨迹")
    result = []
    for path in paths:
        if not isinstance(path, (list, tuple)) or not path:
            raise ValueError("打码轨迹不能为空")
        points = []
        for row in path:
            if (not isinstance(row, (list, tuple)) or len(row) != 5
                    or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in row)):
                raise ValueError("打码关键帧格式无效")
            t, x, y, w, h = row
            if not (0 <= t <= length + 1e-5 and 0 <= x < 1 and 0 <= y < 1 and
                    w > 0 and h > 0 and x+w <= 1.00001 and y+h <= 1.00001):
                raise ValueError("打码关键帧超出镜头时间或画面范围")
            # FFmpeg sendcmd intervals have microsecond precision.
            t = round(t, 6)
            if points and t <= points[-1][0]:
                raise ValueError("打码关键帧时间必须严格递增")
            points.append((t, x, y, x+w, y+h))
        if points[0][0] > 0:
            points.insert(0, (0, *points[0][1:]))
        result.append(points)
    return result


def _mosaic_filter(paths, width, style=None):
    """Pixelate a fixed grid and copy only the union of moving rectangles.

    Run on each source frame after resizing, before padding or retiming. TI is
    FFmpeg's fractional position between two keys. A final open-ended interval
    holds the last rectangle through the last frame, even for a one-key path.
    """
    if paths is None:
        return ""
    style = style or {"kind": "pixel"}
    widest = max(r-x for path in paths for _, x, _, r, _ in path)
    divisor = 8 if style["kind"] == "coarse" else 16
    block = max(8, 2 * math.ceil(width * widest * (style.get("strength", 100)/100) / divisor))
    commands, boxes = [], []
    for i, path in enumerate(paths):
        target = f"drawbox@mask{i}"
        color = "0x171922" if style["kind"] == "black" else "white"
        boxes.append(f"{target}=x=0:y=0:w=iw:h=ih:t=fill:c={color}")
        for a, b in zip(path, path[1:] + [path[-1]]):
            interval = f"{a[0]:.6f}" + (f"-{b[0]:.6f}" if b[0] > a[0] else "")

            def edge(j, dim, rounding):
                pos = f"{a[j]:.12g}"
                if a[j] != b[j]:
                    pos += f"{b[j]-a[j]:+.12g}*TI"
                return f"2*{rounding}({dim}*({pos})/2)"

            # Round outwards to complete 4:2:0 chroma pairs.
            x, y = edge(1, 'W', 'floor'), edge(2, 'H', 'floor')
            rect = (x, y, edge(3, 'W', 'ceil') + '-' + x, edge(4, 'H', 'ceil') + '-' + y)
            changes = (f"[expr] {target} {key} {v}" for key, v in zip("xywh", rect))
            commands.append(interval + " " + ",".join(changes))
    rectangles = f"sendcmd='{';'.join(commands)}',{','.join(boxes)},"
    if style["kind"] == "black":
        return "format=yuv420p," + rectangles
    # A YUV white box is (235,128,128). Saturate every nonzero mask plane
    # to 255 so no color or detail from the unfiltered picture bleeds through.
    return ("format=yuv420p,split=3[base][pixels][mask];"
            f"[pixels]pixelize=w={block}:h={block}:mode=avg[coarse];"
            f"[mask]lutyuv=y=0:u=0:v=0,{rectangles}"
            "lutyuv=y=val*255:u=val*255:v=val*255[rect];"
            "[base][coarse][rect]maskedmerge,")


def _render_picture(item, media, w, h, count, dest, update, *, phase=0.):
    # Trim before applying the moving crop or changing the clock. Padding clones
    # only the last retained frame. No neighboring shot may fill the remainder.
    # Integer ticks represent 24/25/30/50/60 fps and their 1000/1001 variants
    # exactly. Microseconds alone make half-frame rounding depend on the cut.
    ticks = 12_000_000
    styles = item.mosaic_styles
    # Keep one native FFmpeg graph for uniform grid or solid-color masks.
    # Mixed layers and artwork use the exact same FFmpeg frame clock.
    composite = item.mosaic_widths is not None or item.mosaic_absent is not None or (
        styles and (styles[0]["kind"] in ("image", "blur")
                    or any(style != styles[0] for style in styles[1:])))
    area_width = min(w, h * media.width / media.height)
    masking = ("format=yuv420p," if composite else
               _mosaic_filter(item.mosaic, area_width, styles[0] if styles else None))
    vf = (f"trim=start=0:end={item.length:.6f},"
          + _crop_filter(item.crop, media)
          + f"scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2,"
          + masking
          + f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
          f"tpad=stop_mode=clone:stop={count + 2},"
          f"settb=1/{ticks},setpts=round((PTS-STARTPTS)*{item.duration / item.length:.12g})"
          f"+({round(phase * ticks)}),"
          f"fps={_FPS}:start_time=0")
    args = [*_input(item.source, "-ss", f"{item.start:.6f}", "-t", f"{item.length:.6f}"),
            "-map", "0:V:0", "-an", *_NO_META]
    if len(vf) > 4000:
        # Avoid command-line length limits on Windows.
        script = dest.with_suffix(".filter")
        script.write_text(vf, encoding="ascii")
        args += ["-/filter:v", str(script)]
    else:
        args += ["-vf", vf]
    output = [*_H264, "-crf", "19", "-bf", "0", "-video_track_timescale", "90000",
              "-frames:v", str(count), "-abort_on", "empty_output", str(dest)]
    if composite:
        _mosaic_styles.render(item, media, w, h, count, args, output, update)
    else:
        _run(args + output, update, item.duration)


_SAMPLE_RATE = 48000
_FPS = 30
_BYTES_PER_SAMPLE = 4  # signed 16-bit stereo


def _audio_seek(item):
    # A whole second falls on the sample grid of both the input and output,
    # even for 44.1 -> 48 kHz. Leave decoder warm-up time before a cut.
    return max(0, math.floor(item.start - .08))


def _sound_filters(item, samples, fade_in, fade_out):
    offset = _audio_seek(item) * _SAMPLE_RATE
    first = round(item.start * _SAMPLE_RATE) - offset
    last = max(first + 1, round(item.end * _SAMPLE_RATE) - offset)
    filters = [
        f"aresample={_SAMPLE_RATE}:async=1:first_pts=0",
        f"atrim=start_sample={first}:end_sample={last}", "asetpts=PTS-STARTPTS",
    ]
    if not math.isclose(item.speed, 1, rel_tol=1e-5):
        # Maintain pitch and keep each atempo step inside the [0.5, 2] range.
        steps = max(1, math.ceil(abs(math.log2(item.speed))))
        filters.extend([f"atempo={item.speed ** (1 / steps):.12g}"] * steps)
    filters.extend([f"apad=whole_len={samples}", f"atrim=end_sample={samples}"])
    edge = min(round(0.008 * _SAMPLE_RATE), samples // 2)
    if edge and fade_in:
        filters.append(f"afade=t=in:ss=0:ns={edge}")
    if edge and fade_out:
        filters.append(f"afade=t=out:ss={samples - edge}:ns={edge}")
    return ",".join(filters)


def _render_sound(track, folder, total_samples, progress):
    """Concatenate PCM at sample boundaries and encode AAC once at final mux."""
    import shutil

    dest = folder / "audio.pcm"
    scratch = folder / "range.pcm"
    written = 0
    elapsed = 0.0
    with dest.open("wb") as out:
        for i, item in enumerate(track):
            elapsed += item.duration
            end = (total_samples if i == len(track) - 1
                   else min(total_samples, round(elapsed * _SAMPLE_RATE)))
            count = end - written
            if count <= 0:
                continue
            if item.source is not None:
                msg = f"拼接原声 · {i + 1}/{len(track)}"
                progress(written / total_samples, msg)
                af = _sound_filters(item, count, i > 0, i < len(track) - 1)
                # Decode a small margin for the resampler. atrim discards both
                # margins before tempo adjustment, padding and splice fades.
                seek = _audio_seek(item)
                args = [*_input(item.source, "-ss", str(seek), "-t", f"{item.end - seek + .02:.6f}"),
                        "-map", "0:a:0", "-vn", *_NO_META, "-af", af, "-ar", str(_SAMPLE_RATE),
                        "-ac", "2", "-c:a", "pcm_s16le", "-f", "s16le", str(scratch)]
                _run(args, lambda q: progress((written + q * count) / total_samples, msg),
                     item.duration)
                if scratch.stat().st_size > count * _BYTES_PER_SAMPLE:
                    raise RuntimeError("音频片段超出目标长度")
                with scratch.open("rb") as part:
                    shutil.copyfileobj(part, out, 1 << 20)
                scratch.unlink()
            # An absent source or shorter original audio leaves silence in place.
            out.seek(end * _BYTES_PER_SAMPLE)
            written = end
        out.truncate(total_samples * _BYTES_PER_SAMPLE)
    return dest


def export_video(clips: list[dict], dest: Path, progress, mute: bool = False):
    """Edit local sources with optional source-time crops, retiming and audio overrides.

    Each clip has source/start/end. duration controls the output length, crop
    contains size and [time,x,y] keys, mosaic contains one or more paths of
    [source seconds, x, y, width, height] keys relative to this clip's start.
    Optional mosaic_styles specifies one appearance per path, in draw order.
    Optional mosaic_widths carries one stepwise [source seconds, normalized
    reference width] profile per path for shots with a reselected target.
    Optional mosaic_absent contains one list of source-relative [start, end)
    intervals per path. Only that mask is suspended within each interval.
    Normalized mosaics and crops are exclusive. Audio overrides the source sound with
    a separate source/start/end range. An explicit audio=None silences a range.
    """
    dest = _local(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    progress(0, "检查原始素材")
    media, video, audio = _assemble(clips, dest, mute)
    main = media[video[0].source]
    scale = min(1, 1280 / max(main.width, main.height), 720 / min(main.width, main.height))
    w, h = (max(2, int(dim * scale / 2) * 2) for dim in (main.width, main.height))
    total = sum(v.duration for v in video)
    picture_share = 0.78 if audio else 0.92
    done = 0.0
    written = 0
    with tempfile.TemporaryDirectory(dir=TEMP) as d:
        folder = Path(d)
        manifest = []
        for i, item in enumerate(video):
            part = folder / f"{i:06d}.mov"
            count = max(1, round((done + item.duration) * _FPS) - written)
            # Keep the same frame cadence as one continuous conversion. The
            # number of frames is already rounded on the cumulative clock;
            # carry the fractional remainder into the sampling phase as well.
            # Stay inside the first frame even for sub-frame edits.
            phase = max(-.4999, min(.4999, done * _FPS - written)) / _FPS
            msg = f"渲染原片 · {i + 1}/{len(video)}"
            progress(done / total * picture_share, msg)
            _render_picture(item, media[item.source], w, h, count, part,
                            lambda q: progress((done + q * item.duration) / total * picture_share, msg),
                            phase=phase)
            manifest.append(f"file '{part.name}'")
            done += item.duration
            written += count
        listing = folder / "files.txt"
        listing.write_text("\n".join(manifest), encoding="ascii")
        result = folder / "result.mp4"
        args = ["-protocol_whitelist", "file", "-f", "concat", "-safe", "1", "-i", str(listing)]
        if audio:
            pcm = _render_sound(audio, folder, written * (_SAMPLE_RATE // _FPS),
                                lambda q, msg: progress(0.78 + 0.14 * q, msg))
            args += ["-protocol_whitelist", "file", "-f", "s16le", "-ar", str(_SAMPLE_RATE),
                     "-ac", "2", "-i", str(pcm)]
        args += ["-map", "0:v:0", "-c:v", "copy", *_NO_META]
        if audio:
            args += ["-map", "1:a:0", *_AAC]
        args += ["-movflags", "+faststart", str(result)]
        _run(args, lambda f: progress(0.92 + 0.07 * f, "封装视频"), total)
        result.replace(dest)
    progress(1, "导出完成")
    return dest
