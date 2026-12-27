"""Conform a fixed four-webcam panel recording to the original feeds, for rendering only.

The planner sees the unmarked thumbnail crops. Both renders use the same
higher-resolution substitute wherever the centre feed and one *allowed*
thumbnail match frame by frame, never using a participant or speaker label.
"""
from pathlib import Path
import json
import subprocess

import cv2
import numpy as np

from algorithms.video import engine
from configs import local

ROOT = local.CACHE / "temp/dialogue"
PANEL = ROOT / "spare/panel96-cfr.mp4"
DEST = ROOT / "meeting/hq"
FPS = 25
COUNT = 2400
SEATS = "ABCD"
ALLOWED = "BCD"
# 120x120 video tiles, with the outer four pixels and lower name band excluded.
# The full feed is a 720-wide centre crop of the same 16:9 frame at 6x scale.
MAIN = (304, 30, 672, 516)


def crops(img):
    return [img[126+124*i:212+124*i, 1146:1258] for i in range(4)]


def read(path, size):
    camera = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    try:
        if not camera.isOpened() or abs(camera.get(5)-FPS) > .001:
            raise ValueError(f"Expected {FPS} fps: {path}")
        for _ in range(COUNT):
            ok, frame = camera.read()
            if not ok or frame.shape[1::-1] != size:
                raise ValueError(f"Frame missing or wrong size: {path}")
            yield frame
        if camera.grab():
            raise ValueError(f"Unexpected trailing frames: {path}")
    finally:
        camera.release()


def compare(image):
    x, y, w, h = MAIN
    large = cv2.cvtColor(image[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
    main = cv2.resize(large, (112, 86), interpolation=cv2.INTER_AREA).astype(np.float32)
    small = np.stack([cv2.cvtColor(t, cv2.COLOR_BGR2GRAY) for t in crops(image)]).astype(np.float32)
    # Correlation alone accepts darkened copies during the platform's fades.
    # Test luminance, contrast and pixel residuals against the live thumbnail too.
    centre = main-main.mean()
    means = small.mean((1, 2))
    scales = small.std((1, 2))
    corr = ((small-means[:, None, None])*centre).mean((1, 2))/(scales*main.std()+1.e-5)
    best = int(np.argmax(corr))
    error = np.abs(small[best]-main).mean()
    delta = abs(means[best]-main.mean())
    contrast = main.std()/(scales[best]+1.e-5)
    runner = np.partition(corr, -2)[-2]
    ok = (corr[best] >= .95 and corr[best]-runner >= .45 and error <= 10.
          and delta <= 6. and scales[best] >= 20 and .86 <= contrast <= 1.14)
    return (best if ok else -1), (corr[best], runner, error, delta, contrast)


def spans(flags):
    for start, end in np.flatnonzero(np.diff(np.r_[False, flags, False])).reshape(-1, 2):
        # Pad the uncertain region at the transitions by two additional frames.
        a = int(start+2 if start else start)
        b = int(end-2 if end < len(flags) else end)
        if b-a >= FPS//2:
            yield a, b


def select():
    found, scores = zip(*(compare(im) for im in read(PANEL, (1280, 720))))
    found, scores = np.asarray(found), np.asarray(scores)
    reports = {}
    for seat in ALLOWED:
        intervals = list(spans(found == SEATS.index(seat)))
        used = np.zeros(COUNT, bool)
        for a, b in intervals:
            used[a:b] = True
        assert np.all(found[used] == SEATS.index(seat))
        reports[seat] = dict(frames=int(used.sum()), intervals=intervals,
                             seconds=[[a/FPS, b/FPS] for a, b in intervals])
        if used.any():
            reports[seat].update(min_correlation=round(float(scores[used, 0].min()), 5),
                                 max_runner_up=round(float(scores[used, 1].max()), 5),
                                 max_error=round(float(scores[used, 2].max()), 5))
    return dict(input=PANEL.name, fps=FPS, total=COUNT, seats=reports,
                unmatched=int((found == -1).sum()), disallowed=int((found == 0).sum()))


def render(reports):
    scale = "scale=640:480:flags=lanczos,setsar=1"
    x, y, w, h = MAIN
    names = ALLOWED
    branches = "".join(f"[lo{s}]" for s in names)
    feeds = "".join(f"[hi{s}]" for s in names)
    filters = [f"[0:v]split={len(names)+1}[big]{branches}",
               f"[big]crop={w}:{h}:{x}:{y},{scale},split={len(names)}{feeds}"]
    args = [*engine._base(), "-loglevel", "error", "-xerror", "-threads", "3",
            *engine._input(PANEL), "-filter_complex_threads", "3"]
    outputs = []
    for name in names:
        row = SEATS.index(name)
        ranges = reports[name]["intervals"]
        expr = "+".join(f"between(t,{(a-.25)/FPS:.3f},{(b-.75)/FPS:.3f})" for a,b in ranges) or "0"
        filters.append(f"[lo{name}]crop=112:86:1146:{126+124*row},{scale}[base{name}]")
        filters.append(f"[base{name}][hi{name}]overlay=enable='{expr}':shortest=1[v{name}]")
        outputs += ["-map", f"[v{name}]", "-map", "0:a:0", "-c:v", "libx264",
                    "-threads", "2", "-pix_fmt", "yuv420p", "-preset", "veryfast",
                    "-crf", "13", "-c:a", "copy", "-movflags", "+faststart",
                    str(DEST/(name+".mp4"))]
    subprocess.run([*args, "-filter_complex", ";".join(filters), *outputs],
                   cwd=engine.ROOT, env=engine._child_env(), creationflags=engine._FLAGS,
                   timeout=480, check=True)


def _audio(path):
    args = [*engine._base(), "-loglevel", "error", "-xerror", *engine._input(path),
            "-map", "0:a:0", "-c:a", "copy", "-f", "adts", "pipe:1"]
    return subprocess.check_output(args, cwd=engine.ROOT, env=engine._child_env(),
                                   creationflags=engine._FLAGS, timeout=45)


def verify(reports):
    """Check the actual encodes against their own webcam and the chosen resolution."""
    paths = {s: DEST/(s+".mp4") for s in ALLOWED}
    audio = _audio(PANEL)
    if not audio or any(_audio(p) != audio for p in paths.values()):
        raise ValueError("Mismatch in copied audio track")
    masks = {}
    for name, info in reports.items():
        active = np.zeros(COUNT, bool)
        for a, b in info["intervals"]:
            active[a:b] = True
        masks[name] = active
    def reduce(frame):
        return cv2.resize(frame, (56, 43), interpolation=cv2.INTER_AREA).astype(np.float32)
    metrics = {s: [] for s in ALLOWED}
    pictures = [read(p, (640, 480)) for p in paths.values()]
    x, y, w, h = MAIN
    for n, (source, *outputs) in enumerate(zip(read(PANEL, (1280, 720)), *pictures, strict=True)):
        tiles = np.stack([reduce(t) for t in crops(source)])
        main = reduce(source[y:y+h, x:x+w])
        for seat, output in zip(ALLOWED, outputs):
            expected = SEATS.index(seat)
            visible = reduce(output)
            errs = np.abs(tiles-visible).mean((1, 2, 3))
            if int(np.argmin(errs)) != expected:
                raise ValueError(f"Unconfirmed appearance in {seat} at frame {n}")
            reference = main if masks[seat][n] else tiles[expected]
            metrics[seat].append((float(errs[expected]), float(errs[0]),
                                  float(np.abs(visible-reference).mean())))
    result = {}
    for seat, rows in metrics.items():
        z = np.asarray(rows)
        if len(z) != COUNT or z[:, 2].max() > 5.:
            raise ValueError(f"Unconfirmed source framing in {seat}: {z[:, 2].max()}")
        result[seat] = dict(frames=len(z), same_audio=True, max_render_error=round(z[:, 2].max(), 3),
                            min_excluded_distance=round(z[:, 1].min(), 3),
                            max_correct_distance=round(z[:, 0].max(), 3))
    (DEST/"verification.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


if __name__ == "__main__":
    cv2.setNumThreads(1)
    DEST.mkdir(exist_ok=True, parents=True)
    report = select()
    print(json.dumps(report, indent=2), flush=True)
    (DEST/"selection.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    render(report["seats"])
    print("Rendered", DEST, flush=True)
    print(verify(report["seats"]))
