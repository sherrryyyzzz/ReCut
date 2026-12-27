"""Score the archived 20 s mask plans against independent face labels.

Run python scripts/check_scene_masks.py [--events]. No video decoding or model
inference. All frame numbers are zero-based. Boxes use half-open pixel bounds.
"""
import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "output" / "scene-stress"
CASES = ("cook", "street", "talk", "sport", "extra")
WIDTH, HEIGHT, FPS, COUNT = 1280, 720, 30, 600
SAMPLES = range(6, COUNT, 12)
SCREEN = (0, 0, WIDTH, HEIGHT)


def _rectangle(path, t):
    """Match check_screening._mask_area's interpolation and 4:2:0 rounding."""
    i = max(0, bisect_right(path, t, key=lambda point: point[0]) - 1)
    a, b = path[i], path[min(i + 1, len(path) - 1)]
    f = min(1., max(0., (t - a[0]) / (b[0] - a[0]))) if b[0] > a[0] else 0.
    x, y, w, h = (u + f * (v - u) for u, v in zip(a[1:], b[1:]))
    return (2 * math.floor(WIDTH * x / 2), 2 * math.floor(HEIGHT * y / 2),
            2 * math.ceil(WIDTH * (x + w) / 2), 2 * math.ceil(HEIGHT * (y + h) / 2))


def _frames(plan):
    cursor = 0
    for shot in plan:
        start, end = (round(shot[key] * FPS) for key in ("start", "end"))
        if (start != cursor or not start < end <= COUNT or shot["use"] != shot["id"]
                or shot["action"] not in ("keep", "mosaic")):
            raise ValueError(f"Unexpected edit at {shot['id']}")
        paths = shot["m"] if shot["action"] == "mosaic" else []
        absent = shot.get("absent") if paths else None
        if absent and len(absent) != len(paths):
            raise ValueError(f"Wrong number of absence lists at {shot['id']}")
        for n in range(start, end):
            t = round(n / FPS - shot["start"], 6)
            yield n, [_rectangle(path, t) for i, path in enumerate(paths)
                      if not absent or not any(a <= t < b for a, b in absent[i])]
        cursor = end
    if cursor != COUNT:
        raise ValueError(f"Expected {COUNT} source frames, got {cursor}")


def _area(box, masks):
    """Union of clipped rectangles. Count overlapping paths only once."""
    x, y, u, v = box
    clipped = [(max(x, a), max(y, b), min(u, c), min(v, d)) for a, b, c, d in masks
               if max(x, a) < min(u, c) and max(y, b) < min(v, d)]
    if len(clipped) < 2:
        return sum((c - a) * (d - b) for a, b, c, d in clipped)
    edges = sorted({p for a, _, c, _ in clipped for p in (a, c)})
    total = 0
    for left, right in zip(edges, edges[1:]):
        bottom = y
        for top, end in sorted((b, d) for a, b, c, d in clipped if a <= left < c):
            total += (right - left) * max(0, end - max(top, bottom))
            bottom = max(bottom, end)
    return total


def _coverage(face, masks):
    x, y, u, v = face
    if not (0 <= x < u <= WIDTH and 0 <= y < v <= HEIGHT):
        raise ValueError(f"Invalid face box {face}")
    return _area(face, masks) / ((u - x) * (v - y))


def score(plan, labels, events=True, *, offset=6):
    """Count face errors per sample, wrong-target events per time, area per frame."""
    samples = {int(k): v for k, v in labels.items()}
    if offset not in (0, 6) or len(labels) != len(SAMPLES) or set(samples) != set(range(offset, COUNT, 12)):
        raise ValueError(f"Expected every twelfth frame from frame {offset}")
    pixels = full_frames = 0
    rows = []
    for n, masks in _frames(plan):
        covered = _area(SCREEN, masks)
        full = covered >= .95 * WIDTH * HEIGHT
        pixels += covered
        full_frames += full
        if n not in samples:
            continue
        sample = samples[n]
        target = _coverage(sample["a"], masks) if sample["a"] is not None else None
        others = [_coverage(face, masks) for face in sample["b"]]
        rows.append(dict(frame=n, seconds=n / FPS, target=target, others=others, full=full,
                         miss=target is not None and target < .9,
                         spill=sum(value >= .5 for value in others)))

    result = dict(miss=sum(r["miss"] for r in rows),
                  visible=sum(r["target"] is not None for r in rows),
                  spill=sum(r["spill"] for r in rows),
                  others=sum(len(r["others"]) for r in rows),
                  local=sum(r["target"] is not None and r["target"] >= .9 and not r["full"]
                            for r in rows),
                  full=round(full_frames / FPS, 3), full_frames=full_frames,
                  light=sum(.1 <= value < .5 for r in rows for value in r["others"]),
                  wrong=sum(r["miss"] and r["spill"] > 0 for r in rows),
                  area=round(pixels / (COUNT * WIDTH * HEIGHT), 6))
    if events:
        result["events"] = rows
    return result


def audit(events=False):
    labels = json.loads(Path(__file__).with_name("scene_faces.json").read_text("utf8"))
    report = {}
    for case in CASES:
        report[case] = {}
        for version in ("before", "after"):
            plan = json.loads((OUT / case / f"{version}.json").read_text("utf8"))
            report[case][version] = score(plan, labels[case], events)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", action="store_true", help="Include all sampled frames")
    print(json.dumps(audit(parser.parse_args().events), indent=2, allow_nan=False))
