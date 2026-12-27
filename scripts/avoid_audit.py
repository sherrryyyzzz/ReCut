"""Find independently labelled source intervals and inspect the finished MP4s.

runtime/python/python.exe -B -X utf8 scripts/avoid_audit.py --phase before

The labels use the source clock. Each intersection is reported on the source,
original master and edited timelines. A crop may remove the entire subject.
These totals describe review windows, not the duration of visible leaks.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EDIT = ROOT / "data/output/avoid-stress"
WORK = ROOT / "cache/temp/avoid-truth"
PEOPLE = ("p1", "p4", "p6", "p22")
KINDS = ("people", "fragments")


def read(path):
    return path.read_text(encoding="utf8")


def intervals(plan, pid, labels):
    """Account for deleted shots, retiming, and overlapping source clocks."""
    events = []
    offset = 0.
    for r in plan["rows"]:
        if r["action"] == "skip":
            continue
        src = labels[r["video"]]
        a, b = r["source_start"], r["source_end"]
        duration = r["end"] - r["start"]
        if not (0 <= a < b <= src["frames"]/src["fps"] + 1e-6 and duration > 0):
            raise ValueError(f"Invalid clip bounds in {pid} {r['id']}")
        for kind in KINDS:
            for start, end in src[kind][pid]:
                left, right = max(a, start), min(b, end)
                if right - left < 1e-6:
                    continue
                times = [(s-a)*duration/(b-a) for s in (left, right)]
                events.append(dict(shot=r["id"], use=r["use"], kind=kind,
                                   source=[left, right], crop=bool(r.get("crop")),
                                   master=[round(r["start"]+t, 6) for t in times],
                                   output=[round(offset+t, 6) for t in times]))
        offset += duration
    if abs(plan["duration"]-offset) > 1e-6:
        raise ValueError(f"Edited timeline mismatch in {pid}")
    events.sort(key=lambda e: e["output"])
    seconds = {}
    for kind in KINDS:
        seconds[kind] = {
            key: round(sum(e["output"][1]-e["output"][0] for e in events
                           if e["kind"] == kind and e["crop"] == flag), 6)
            for key, flag in (("cropped", True), ("uncropped", False))
        }
    return dict(duration=plan["duration"], review_seconds=seconds, events=events)


def contact_sheets(movie, report, dest, step):
    """Include the boundaries and midpoint, even for very short overlaps."""
    cap = cv2.VideoCapture(str(movie), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or fps <= 0 or count != round(report["duration"]*fps):
            raise ValueError(f"Missing or mismatched movie {movie}")
        samples = {}
        for idx, event in enumerate(report["events"], 1):
            a, b = event["output"]
            first = max(0, math.floor(fps*a + 1e-6))
            last = min(count-1, math.ceil(fps*b - 1e-6)-1)
            for frame in {*range(first, last+1, step), (first+last)//2, last}:
                samples[frame] = idx
        frames = sorted(samples)
        report.update(sample_count=len(frames), sheets=[])
        tiles = []
        for n, frame in enumerate(frames):
            if n == 0 or frame-frames[n-1] > fps*2:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            else:
                for _ in range(frame-frames[n-1]-1):
                    if not cap.grab():
                        raise ValueError(f"Cannot seek {movie} at {frame}")
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Cannot decode {movie} at {frame}")
            idx = samples[frame]
            event = report["events"][idx-1]
            tile = cv2.resize(image, (240, 180), interpolation=cv2.INTER_AREA)
            tile = cv2.copyMakeBorder(tile, 20, 0, 0, 0, cv2.BORDER_CONSTANT)
            crop = "crop" if event["crop"] else "full"
            text = f"{movie.stem} #{idx} {frame/fps:.2f} {event['kind'][0]} {crop}"
            cv2.putText(tile, text, (2, 15), cv2.FONT_HERSHEY_SIMPLEX, .47,
                        (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
            if len(tiles) == 30 or n == len(frames)-1:
                while len(tiles) % 5:
                    tiles.append(np.zeros_like(tile))
                grid = np.vstack([np.hstack(tiles[i:i+5]) for i in range(0, len(tiles), 5)])
                name = f"{movie.stem}-{len(report['sheets'])+1:02d}.jpg"
                if not cv2.imwrite(str(dest/name), grid, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError(dest/name)
                report["sheets"].append(name)
                tiles.clear()
    finally:
        cap.release()


def run(phase, labels, step):
    folder, dest = EDIT/phase, WORK/phase
    dest.mkdir(exist_ok=True, parents=True)
    reports = {}
    for pid in PEOPLE:
        plan = json.loads(read(folder/(pid+".json")))
        result = intervals(plan, pid, labels)
        if step:
            contact_sheets(folder/(pid+".mp4"), result, dest, step)
        reports[pid] = result
        print(pid, result["review_seconds"], result.get("sample_count"), flush=True)
    (dest/"audit.json").write_text(json.dumps(reports, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("before", "trial", "after"), default="after")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--step", type=int, default=12,
                        help="MP4 frame interval, 1 for every frame, 0 for plans only")
    args = parser.parse_args()
    if args.step < 0:
        parser.error("Use --step >= 0")
    source = EDIT/"truth/labels.json"
    if not source.exists():
        source = WORK/"labels.json"
    cv2.setNumThreads(1)
    run(args.phase, json.loads(read(args.labels or source)), args.step)
