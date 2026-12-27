"""Local AMI IN1002 regression excerpt. No project writes, server, or model runs.

    # In a scratch process with pro.PROJECTS and pro.DB redirected below HERE
    doc = make_demo.build(pro.PROJECTS / make_demo.PID, alternate=True)
    pro.save(doc, create=True)

Timeline: 0-2 p6 close; 2-4 p4 only; 4-5.6 same face under a different
ID; 5.6-7.6 p22 only (or alternate with p4 left, p202 right); 7.6-9.6
second primary video with p4 left and p6 right. No mask decisions, portrait
matches, embeddings, or inferred links are put into the fixture.
"""
import json
from pathlib import Path
import shutil
import sqlite3
import subprocess

import cv2
import imageio_ffmpeg


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PID = "c7055de00000cafe"
ORIGIN = "2973817be04144b3"
FPS = 25

# Original shot, first frame within that shot, frame count, ID translation.
# Both wide views use their *own* detections in side.mp4. In particular,
# v5_s19 is synchronized to v1_s18, which identifies the right-hand seat
# as p6. v1_s10:p19 was a separate frontal fragment with a 0.616 portrait
# match to p6 in the original. Keep that split in the default test. The
# alternate deliberately keeps its original p202 ID even in baseline mode.
SOURCES = (
    ("v1", "主剪 · 近景", "main", "master.mp4", (
        ("v1_s3", 34, 50, {"p6": "p6"}),
        ("v1_s4", 25, 50, {"p4": "p4"}),
        ("v1_s10", 64, 40, {"p19": "p600"}),
        ("v1_s14", 20, 50, {"p22": "p22"}),
    )),
    ("v2", "侧机 · 双人远景", "main", "side.mp4", (
        ("v5_s19", 10, 50, {"p29": "p4", "p220": "p6"}),
    )),
    ("v3", "备用 · 同期侧机", "alt", "side.mp4", (
        ("v5_s15", 20, 50, {"p207": "p4", "p202": "p202"}),
    )),
)


def _snapshot():
    uri = (ROOT / "data/recut.sqlite3").as_uri() + "?mode=ro&immutable=1"
    db = sqlite3.connect(uri, uri=True)
    try:
        row = db.execute("SELECT doc FROM projects WHERE id=?", (ORIGIN,)).fetchone()
        if row is None:
            raise LookupError("Missing source project " + ORIGIN)
        return json.loads(row[0])
    finally:
        db.close()


def _cut(source, dest, cuts):
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-hide_banner",
           "-loglevel", "error", "-n", "-filter_complex_threads", "2"]
    graph, pins = [], []
    for i, (start, frames) in enumerate(cuts):
        duration = f"{frames / FPS:.2f}"
        cmd += ["-threads", "1", "-ss", f"{start:.2f}", "-t", duration, "-i", str(source)]
        graph.append(f"[{i}:v]trim=end_frame={frames},setpts=PTS-STARTPTS[v{i}]")
        graph.append(f"[{i}:a]aresample=48000,apad,atrim=duration={duration},asetpts=PTS-STARTPTS[a{i}]")
        pins.append(f"[v{i}][a{i}]")
    graph.append("".join(pins) + f"concat=n={len(cuts)}:v=1:a=1[v][a]")
    cmd += ["-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[a]",
            "-map_metadata", "-1", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast",
            "-threads:v", "2", "-pix_fmt", "yuv420p", "-r", str(FPS), "-g", str(FPS),
            "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(dest)]
    subprocess.run(cmd, check=True, cwd=dest.parent,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _tracks(src, first, count, rename):
    tracks, observed = {}, {}
    for old, new in rename.items():
        def shifted(t):
            return round(t - first / FPS, 6)

        tracks[new] = [[shifted(t), *box] for t, *box in src["tracks"][old]
                       if 0 <= shifted(t) < count / FPS]
        observed[new] = [shifted(t) for t in src["observed"][old]
                         if 0 <= shifted(t) < count / FPS]
        # Never fabricate positions to cover an unsupported interval.
        assert observed[new] == [i / FPS for i in range(0, count, 5)]
        assert tracks[new][0][0] == 0 and tracks[new][-1][0] >= (count - 3) / FPS
        assert any(a <= first / FPS and (b is None or b >= (first + count) / FPS)
                   for a, b in src["support"][old])
    direct = sum(map(len, observed.values()))
    stats = dict(frames=count, direct=direct, flow=count*len(rename)-direct,
                 body_direct=0, body_flow=0)
    return dict(tracks=tracks, observed=observed, incomplete={}, tracking=stats,
                support={p: [[0., None]] for p in tracks},
                people=list(tracks), face_people=list(tracks))


def _jpg(path, image, width, height):
    scaled = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", scaled, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise OSError(f"Failed to encode {path}")
    path.write_bytes(data.tobytes())


def _previews(folder, cap, shot, count, people):
    def edge(im):
        return cv2.resize(im, (8, 6), interpolation=cv2.INTER_AREA)[:, :, ::-1].flatten().tolist()

    for i in range(count):
        ok, image = cap.read()
        if not ok or image.shape[:2] != (540, 720):
            raise ValueError(f"Unexpected media at {shot['id']} frame {i}")
        if i == 0:
            shot["head"] = edge(image)
        if i == count - 1:
            shot["tail"] = edge(image)
        if i != count // 2:
            continue
        _jpg(folder / shot["thumb"], image, 360, 270)
        for person, path in shot["tracks"].items():
            if person in people:
                continue
            _, x, y, w, h = min(path, key=lambda row: abs(row[0] - i / FPS))
            cx, cy = round(720*(x+w/2)), round(540*(y+h/2))
            r = round(.75*max(720*w, 540*h))
            cx, cy = min(720-r, max(cx, r)), min(540-r, max(cy, r))
            thumb = f"faces/{person}.jpg"
            _jpg(folder / thumb, image[cy-r:cy+r, cx-r:cx+r], 192, 192)
            people[person] = dict(id=person, name=f"人物 {person[1:]}", thumb=thumb, secondary=False)


def build(folder, *, fragment=True, alternate=False, masked=True):
    """Build a pre-analyzed scratch doc. Caller owns temporary DB and cleanup."""
    folder = Path(folder).resolve()
    if HERE not in folder.parents or (folder.exists() and any(folder.iterdir())):
        raise ValueError(f"Use an empty scratch project folder under {HERE}")
    original = _snapshot()
    raw = ROOT / "data/projects" / ORIGIN / "raw"
    index = {s["id"]: s for s in original["shots"]}
    assert index["v5_s15"]["paired"] == "v1_s14"
    assert index["v5_s19"]["paired"] == "v1_s18"
    for sub in ("raw", "proxy", "thumbs", "faces"):
        (folder / sub).mkdir(parents=True)
    videos, shots, people = [], [], {}
    for vid, name, role, source, scenes in SOURCES:
        cuts = [(index[s]["start"] + first / FPS, n) for s, first, n, _ in scenes]
        src, proxy = f"raw/{vid}.mp4", f"proxy/{vid}.mp4"
        _cut(raw / source, folder / src, cuts)
        shutil.copyfile(folder / src, folder / proxy)
        cap = cv2.VideoCapture(str(folder/proxy), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        pos = 0
        try:
            for j, (origin, first, count, rename) in enumerate(scenes, 1):
                sid, old = f"{vid}_s{j}", index[origin]
                if not fragment and "p19" in rename:
                    rename = {**rename, "p19": "p6"}
                shot = dict(id=sid, video=vid, role=role, start=pos/FPS, end=(pos+count)/FPS,
                            event="", cut="hard" if j > 1 else "start", exclude=False,
                            feature=old["feature"], view=old["view"], thumb=f"thumbs/{sid}.jpg",
                            **_tracks(old, first, count, rename))
                if sid in ("v1_s4", "v3_s1"):
                    shot.update(event="同步 004", auto_event="同步 004")
                if role == "alt":
                    shot.update(paired="v1_s4", cut="sync",
                                sync=dict(old["sync"], offset=-5.6, overlap=2.0))
                _previews(folder, cap, shot, count, people)
                shots.append(shot)
                pos += count
            assert not cap.read()[0]
        finally:
            cap.release()
        videos.append(dict(id=vid, name=name, role=role, source=src, proxy=proxy,
                           duration=pos/FPS, width=720, height=540, audio=True))
    report = next(s for s in original["sync_reports"] if s["main"]=="v1" and s["alt"]=="v5")
    sync = dict(report, alt="v3", matched=1, offset=-5.6, audio_offset=-5.6, overlap=2.,
                reason="沿用原素材的同期声音对齐结果，按节选时间重定位")
    edits = {"v1_s4": {"exclude": True}} if alternate else {}
    settings = dict(blocked=["p6"] if masked else [], mosaic=["p6"] if masked else [],
                    mosaic_styles={}, overrides={}, edits=edits, labels={"p6": "米色衬衫"},
                    clues={}, keywords=[])
    return dict(id=folder.name, name="跨镜头打码 · 组会节选", credit=original["credit"]+" · 测试节选",
                people=list(people.values()), videos=videos, shots=shots, warning="", rev=0,
                settings=settings, sync_reports=[sync], preview_audio="main")
