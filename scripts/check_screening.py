"""Check the current project plan against a standalone screening MP4.

runtime/python/python.exe -B scripts/check_screening.py PROJECT_ID PATH.mp4
Default: keep main audio and timing. Use --audio follow or --audio mute to
match other exports, adding --align for length-matched alternate footage.

Read-only verification. Compare the central visible region and, on masked
clips, each planned mosaic rectangle at output resolution. A flat image can
look unchanged after averaging. This checks rendering, not identity or coverage.
"""
from configs import local

import argparse
from bisect import bisect_right
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np

from algorithms.video import engine, _mosaic_styles
from algorithms.video.privacy import frame_map
from backend import projects

RATE = engine._SAMPLE_RATE
FPS = engine._FPS
SAMPLE_BYTES = 4  # 16-bit stereo
WINDOW = RATE * 3
MAX_LAG = RATE // 5


@contextmanager
def _reader(path):
    capture = cv2.VideoCapture(str(engine._local(path)), cv2.CAP_FFMPEG)
    try:
        if not capture.isOpened():
            raise ValueError(f"视频无法解码 {Path(path).name}")
        yield capture
    finally:
        capture.release()


def _region(image):
    """A fixed-size signature sampled from a resolution-independent region."""
    h, w = image.shape[:2]
    top, bottom = int(.10*h), max(1, round(.85*h))
    left, right = int(.03*w), max(1, round(.97*w))
    return cv2.resize(image[top:bottom, left:right], (64, 36), interpolation=cv2.INTER_AREA)


def _window(image, crop, t):
    if not crop:
        return image
    points = crop["points"]
    i = max(0, bisect_right(points, t, key=lambda p: p[0]) - 1)
    a, b = points[i], points[min(i+1, len(points)-1)]
    ratio = min(1., max(0., (t-a[0])/(b[0]-a[0]))) if b[0] > a[0] else 0.
    h, w = image.shape[:2]
    x = round(w * (a[1] + (b[1]-a[1])*ratio))
    y = round(h * (a[2] + (b[2]-a[2])*ratio))
    cw, ch = int(w*crop["size"]/2)*2, int(h*crop["size"]/2)*2
    return image[y:y+ch, x:x+cw]


@dataclass
class _Reference:
    time: float
    signature: np.ndarray
    source_size: tuple
    visible: tuple | None = None
    patches: tuple = ()
    hidden: tuple = ()


def _mask_area(path, t, width, height):
    """Interpolate at the decoded source time and cover complete chroma pairs."""
    i = max(0, bisect_right(path, t, key=lambda row: row[0]) - 1)
    a, b = path[i], path[min(i+1, len(path)-1)]
    f = min(1., max(0., (t-a[0])/(b[0]-a[0]))) if b[0] > a[0] else 0.
    x, y, w, h = (u + f*(v-u) for u, v in zip(a[1:], b[1:]))
    x0, y0 = 2*math.floor(width*x/2), 2*math.floor(height*y/2)
    x1, y1 = 2*math.ceil(width*(x+w)/2), 2*math.ceil(height*(y+h)/2)
    return slice(y0, min(y1, height)), slice(x0, min(x1, width))


def _appearances(clip):
    styles = clip.get("mosaic_styles", [{"kind": "pixel"}] * len(clip["mosaic"]))
    if not styles or len(styles) != len(clip["mosaic"]):
        raise ValueError("打码样式与轨迹数量不符")
    loaded = {}
    result = []
    for style in styles:
        art = None
        if style["kind"] == "image":
            path = engine._local(style["path"])
            if path not in loaded:
                data = np.fromfile(str(path), np.uint8)
                image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
                if image is None or image.dtype != np.uint8:
                    raise ValueError("无法核对打码图片")
                if image.ndim == 2:
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
                if image.shape[2] == 4 and image[:, :, 3].min() < 255:
                    raise ValueError("打码图片含有透明区域")
                loaded[path] = image[:, :, :3]
            art = loaded[path]
        result.append((style["kind"], style.get("strength", 100), art))
    return result


def _center_art(art, w, h):
    ih, iw = art.shape[:2]
    magnification = max(w/iw, h/ih)
    sx = (np.arange(w, dtype=np.float32)+.5-w/2)/magnification + (iw-1)/2
    sy = (np.arange(h, dtype=np.float32)+.5-h/2)/magnification + (ih-1)/2
    mx, my = np.meshgrid(sx, sy)
    return cv2.remap(art, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _mosaic_reference(source, paths, styles, t, output_size, profiles=None, hidden=()):
    """Predict the picture independently using decoded BGR and an integral image."""
    width, height = output_size
    oh, ow = source.shape[:2]
    # Fit and round to even dimensions before laying the grid. The 4:2:0
    # encoder aligns padding down to even offsets, including portrait inputs.
    fw, fh = min(width, height*ow/oh), min(height, width*oh/ow)
    w, h = 2*(int(fw+.5)//2), 2*(int(fh+.5)//2)
    px, py = 2*((width-w)//4), 2*((height-h)//4)
    visible = slice(py, py+h), slice(px, px+w)
    image = cv2.resize(source, (w, h), interpolation=cv2.INTER_CUBIC)
    # Each grid starts at the unpadded origin. Average whole blocks, including
    # pixels beyond the mask, and clip only at image edges.
    widest = max((x+dw)-x for path in paths for _, x, _, dw, _ in path)
    integral = cv2.integral(image) if any(k not in ("image", "black") for k, _, _ in styles) else None
    grids, regions = {}, []
    for i, (path, (kind, strength, art)) in enumerate(zip(paths, styles)):
        y, x = _mask_area(path, t, w, h)
        regions.append((y, x))
        # Keep the suspended area in the full-resolution check. It should
        # contain source pixels, or another active layer if the regions overlap.
        if hidden and hidden[i]:
            continue
        if kind == "image":
            image[y, x] = _center_art(art, x.stop-x.start, y.stop-y.start)
        elif kind == "black":
            image[y, x] = (34, 25, 23)
        elif kind in ("pixel", "coarse", "blur"):
            divisor = 16 if kind == "pixel" else 8
            width_at_t = (next(v for start, v in reversed(profiles[i]) if start <= t)
                          if profiles else widest)
            block = max(8, 2*math.ceil(fw*width_at_t*(strength/100)/divisor))
            if block not in grids:
                ys = np.append(np.arange(0, h, block), h)
                xs = np.append(np.arange(0, w, block), w)
                corners = integral[ys[:, None], xs]
                sums = np.diff(np.diff(corners, axis=0), axis=1)
                areas = np.diff(ys)[:, None] * np.diff(xs)
                grids[block] = np.rint(sums / areas[:, :, None]).astype(np.uint8)
            colors = grids[block]
            if kind == "blur":
                size = (colors.shape[1]*block, colors.shape[0]*block)
                image[y, x] = cv2.resize(colors, size, interpolation=cv2.INTER_LINEAR)[y, x]
            else:
                image[y, x] = colors[np.arange(y.start, y.stop)[:, None] // block,
                                     np.arange(x.start, x.stop) // block]
        else:
            raise ValueError("无法核对未知打码样式")
    # Overlapping areas must reflect all layers in draw order.
    return _region(image), visible, tuple((area, image[area].copy()) for area in regions)


def _source_frames(cap, clip, output_size):
    """Decode a selected span only. Never admit a frame across the edit."""
    lo, hi = clip["start"], clip["end"]
    styles = _appearances(clip) if "mosaic" in clip else None
    profiles = None
    if "mosaic_widths" in clip:
        profiles = _mosaic_styles.validate_widths(clip["mosaic_widths"], len(styles or []), hi-lo)
    absences = []
    if "mosaic_absent" in clip:
        absences = _mosaic_styles.validate_absent(clip["mosaic_absent"], len(styles or []), hi-lo)
    if lo > .5:
        cap.set(cv2.CAP_PROP_POS_MSEC, (lo-.5)*1000)
    fps = cap.get(cv2.CAP_PROP_FPS)
    last = -1.
    while True:
        ok, image = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        if (not math.isfinite(t) or t <= last) and fps > 0:
            t = (cap.get(cv2.CAP_PROP_POS_FRAMES)-1)/fps
        last = t
        if t >= hi-1e-6:
            break
        if t < lo-1e-6:
            continue
        if styles:
            when = round(t-lo, 6) if profiles or absences else t-lo
            hidden = tuple(any(a <= when < b for a,b in gaps) for gaps in absences)
            signature, visible, patches = _mosaic_reference(image, clip["mosaic"], styles,
                                                            when, output_size, profiles, hidden)
            yield _Reference(t, signature, image.shape[:2], visible, patches, hidden)
        else:
            part = _window(image, clip.get("crop"), t-lo)
            yield _Reference(t, _region(part), part.shape[:2])


def _unpad(image, original):
    """Recover the visible image from a centered aspect-preserving export."""
    h, w = image.shape[:2]
    oh, ow = original
    scale = min(w/ow, h/oh)
    tw, th = max(1, round(ow*scale)), max(1, round(oh*scale))
    x, y = (w-tw)//2, (h-th)//2
    return image[y:y+th, x:x+tw]


def _errors(observed, visible, reference):
    central = sum(cv2.mean(cv2.absdiff(observed, reference.signature))[:3])/3
    if not reference.patches:
        return central, 0.
    # A small missing mask can be invisible in the downsampled central
    # signature. Give every rectangle the same threshold independently.
    local = max(sum(cv2.mean(cv2.absdiff(visible[area], expected))[:3])/3
                for area, expected in reference.patches)
    return max(central, local), local


def verify_frames(clips, spans, dest, max_mae=12.):
    """Two reference frames and one output frame are enough per comparison."""
    expected = spans[-1]["end"]
    count = compared = failures = 0
    elapsed = 0.
    masked = mask_failures = 0
    absent_frames = clear_frames = 0
    worst_mask = 0.
    worst = total = 0.
    samples = []
    selected = Counter()
    with _reader(dest) as out:
        fps = out.get(cv2.CAP_PROP_FPS)
        width, height = (int(out.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("无法读取成片帧率")
        for clip, span in zip(clips, spans):
            if count != span["start"]:
                break  # output ended early
            n = span["end"] - span["start"]
            length = clip["end"] - clip["start"]
            duration = clip.get("duration", length)
            profiled = "mosaic_widths" in clip or "mosaic_absent" in clip
            phase = max(-.4999, min(.4999, elapsed*FPS-span["start"]))
            elapsed += duration
            with _reader(clip["source"]) as raw:
                frames = _source_frames(raw, clip, (width, height))
                left = next(frames, None)
                if left is None:
                    raise ValueError(f"选中镜头没有可解码画面 {span['shot']}")
                origin = left.time
                never_visible = set(range(len(left.hidden)))
                right = next(frames, None)
                for j in range(n):
                    ok, image = out.read()
                    if not ok:
                        break
                    if profiled:
                        # A frame assigned to the next side of a reselection
                        # must not excuse a premature switch. Predict the last
                        # source timestamp rounding into this output slot.
                        t = origin + (j+.5-phase)*length/(duration*FPS) - 1e-9
                    else:
                        t = clip["start"] + (j+.5) / n * length
                    while right is not None and right.time <= t:
                        left, right = right, next(frames, None)
                    visible = image[left.visible] if left.visible else _unpad(image, left.source_size)
                    observed = _region(visible)
                    # Ordinary checks allow adjacent samples bracketing the
                    # target time. Profiled shots enforce the switch frame.
                    candidates = (left,) if profiled else (left, right)
                    err, mask_err = min(_errors(observed, visible, ref)
                                        for ref in candidates if ref is not None)
                    if left.patches:
                        masked += 1
                        mask_failures += int(mask_err > max_mae)
                        worst_mask = max(worst_mask, mask_err)
                    if left.hidden:
                        never_visible.difference_update(i for i, hidden in enumerate(left.hidden) if not hidden)
                        absent_frames += int(any(left.hidden))
                        clear_frames += int(all(left.hidden))
                    total += err
                    worst = max(worst, err)
                    if err > max_mae:
                        failures += 1
                        if len(samples) < 10:
                            samples.append(dict(frame=count, seconds=round(count/fps, 4),
                                                shot=span["shot"], mae=round(err, 2)))
                    count += 1
                    compared += 1
                    selected[span["action"]] += 1
                if never_visible and count == span["end"]:
                    raise ValueError("离开画面的时段覆盖了该轨迹的全部成片帧")
        while out.grab():
            count += 1
    return dict(ok=count == compared == expected and abs(fps-FPS) < .01 and not failures,
                expected_frames=expected, decoded_frames=count, checked_frames=compared,
                fps=round(fps, 5), width=width, height=height,
                expected_seconds=round(expected/FPS, 6), seconds=round(count/fps, 6),
                frames_by_action=dict(selected), max_allowed_mae=max_mae,
                mean_mae=round(total/max(1, compared), 3), worst_mae=round(worst, 3),
                mismatches=failures, first_mismatches=samples,
                **(dict(mosaic_absent_frames=absent_frames, mosaic_clear_frames=clear_frames)
                   if absent_frames else {}),
                **(dict(mosaic_checked_frames=masked, mosaic_mismatches=mask_failures,
                        worst_mosaic_mae=round(worst_mask, 3)) if masked else {}))


@contextmanager
def _pcm(path, filters=""):
    cmd = [*engine._base(), "-loglevel", "error", "-xerror", *engine._input(path),
           "-map", "0:a:0", "-vn", "-af", f"aresample={RATE}:async=1:first_pts=0"+filters,
           "-ar", str(RATE), "-ac", "2", "-f", "s16le", "pipe:1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          cwd=local.ROOT, env=engine._child_env(), creationflags=engine._FLAGS) as proc:
        try:
            yield proc.stdout
            while proc.stdout.read(1 << 16):
                pass
            if proc.wait():
                raise ValueError(f"音频解码失败 {Path(path).name}")
        finally:
            if proc.poll() is None:
                proc.kill()


@contextmanager
def _expected_pcm(track, count):
    # The common case of an uninterrupted original recording is checked
    # directly against its source, without rendering another edit.
    first = track[0]
    if len(track) == 1 and math.isclose(first.speed, 1, rel_tol=1e-5):
        a, b = round(first.start*RATE), round(first.end*RATE)
        chain = (f",atrim=start_sample={a}:end_sample={b},asetpts=PTS-STARTPTS,"
                 f"apad=whole_len={count},atrim=end_sample={count}")
        with _pcm(first.source, chain) as stream:
            yield stream
    else:
        # Multi-file or retimed edits include the actual fades and mute ranges.
        # Keep the intermediate PCM on project-local disk, never in RAM.
        with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as tmp:
            path = engine._render_sound(track, Path(tmp), count, lambda *_: None)
            with path.open("rb") as stream:
                yield stream


def _read(stream, n):
    return np.frombuffer(stream.read(n*SAMPLE_BYTES), dtype="<i2").reshape(-1, 2).astype(np.float32)


def compare_audio(reference, actual, count, tolerance_ms=20.):
    """Signed window lags. Positive means the exported sound arrives later."""
    valid = silent = low = ambiguous = consumed = 0
    first = last = least = greatest = None
    minimum_score = 1.
    examples = []
    while consumed < count:
        n = min(WINDOW, count-consumed)
        a, b = _read(reference, n), _read(actual, n)
        if len(a) != n or len(b) != n:
            consumed += len(b)
            low += 1
            break
        start = consumed
        consumed += n
        if n < RATE//20:
            continue
        margin = min(MAX_LAG, n//5)
        core = a[margin:-margin]
        if np.std(core, axis=0).max() < 25:
            silent += 1
            if np.std(b[margin:-margin], axis=0).max() >= 100:
                low += 1
            continue
        scores = cv2.matchTemplate(b[None, :, :], core[None, :, :], cv2.TM_CCOEFF_NORMED)[0]
        peak = int(np.argmax(scores))
        score = float(scores[peak])
        minimum_score = min(minimum_score, score)
        if score < .75:
            low += 1
            continue
        scores[max(0, peak-240):peak+241] = -1
        if float(scores.max()) > score-.015:
            ambiguous += 1
            continue
        lag = peak-margin
        if first is None:
            first = least = greatest = lag
        last = lag
        least, greatest = min(least, lag), max(greatest, lag)
        valid += 1
        if abs(lag)*1000/RATE > tolerance_ms and len(examples) < 10:
            examples.append(dict(seconds=round(start/RATE, 3), offset_samples=lag))
    while extra := actual.read(1 << 16):
        consumed += len(extra)//SAMPLE_BYTES
    peak = max(abs(least), abs(greatest)) if valid else None
    width = greatest-least if valid else None
    ms = lambda x: round(x*1000/RATE, 4) if x is not None else None
    # One AAC access unit of tail padding is normal. Variation and constant
    # latency are separate failures; a recording delayed by a fixed amount
    # does not drift but still should not pass sync verification.
    ok = bool(valid and not low and count <= consumed < count+1024
              and max(peak, width)*1000/RATE <= tolerance_ms)
    return dict(ok=ok, status=("aligned" if ok else "insufficient_signal" if not valid and not low
                               else "mismatch"), sample_rate=RATE, expected_samples=count,
                decoded_samples=consumed, windows=valid, quiet_windows=silent,
                weak_windows=low, ambiguous_windows=ambiguous,
                minimum_correlation=round(minimum_score, 4) if valid or low else None,
                max_abs_offset_samples=peak, max_abs_offset_ms=ms(peak),
                start_to_end_drift_ms=ms(last-first) if valid > 1 else None,
                lag_range_ms=ms(width), limit_ms=tolerance_ms,
                late_or_early_windows=examples)


def check(doc, dest, mode="main", align=False, max_mae=12., tolerance_ms=20.):
    dest = engine._local(dest)
    if dest.suffix.lower() != ".mp4" or not dest.is_file():
        raise ValueError("请选择工程目录内已有的 MP4 成片")
    if not 0 < max_mae <= 255 or not 0 <= tolerance_ms < 200:
        raise ValueError("画面阈值须在 0 至 255 之间，声音偏移容差须小于 200 毫秒")
    clips = projects.clips_for(doc, mode, align)
    _, plan = projects.decisions(doc)
    spans = frame_map(plan, clips)
    picture = verify_frames(clips, spans, dest, max_mae)
    count = spans[-1]["end"] * (RATE//FPS)
    media = engine._probe(dest)
    _, _, track = engine._assemble(clips, dest, mute=mode == "mute")
    if not track:
        sound = dict(ok=not media.audio, status="unexpected_audio" if media.audio else "silent_export")
    elif not media.audio:
        sound = dict(ok=False, status="missing_audio")
    else:
        with _expected_pcm(track, count) as ref, _pcm(dest) as rendered:
            sound = compare_audio(ref, rendered, count, tolerance_ms)
    duration_ok = abs(media.duration-count/RATE) <= 1/FPS
    return dict(ok=picture["ok"] and sound["ok"] and duration_ok,
                project=doc["id"], revision=doc.get("rev"), file=dest.name,
                mode=mode, align=align or mode=="main", shots=len(spans),
                container_seconds=media.duration, duration_ok=duration_ok,
                picture=picture, audio=sound)


def main():
    parser = argparse.ArgumentParser(description="将本地 MP4 与工程当前重剪计划、原始音轨核对")
    parser.add_argument("project_id", help="工作台的工程 ID")
    parser.add_argument("mp4", type=Path, help="单独的重剪版 MP4，不能是并排对比版")
    parser.add_argument("--audio", choices=("main", "follow", "mute"), default="main")
    parser.add_argument("--align", action="store_true", help="按主片匹配镜头时长")
    parser.add_argument("--max-mae", type=float, default=12.)
    parser.add_argument("--tolerance-ms", type=float, default=20.)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    try:
        result = check(projects.get(args.project_id), args.mp4, args.audio,
                       args.align, args.max_mae, args.tolerance_ms)
    except (KeyError, ValueError, OSError, RuntimeError, cv2.error, subprocess.SubprocessError) as exc:
        print(json.dumps(dict(ok=False, error=str(exc)), ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
