"""Score the 116 s return test with offline face annotations and archived plans.

Run runtime/python/python.exe -B scripts/check_return_masks.py [--name before] [--events].
This checks geometry in source pixels. Check the rendered movies separately.
Frame numbers and indices in each frame's list of other participants are zero-based.
The 387 evenly spaced observations and the extra close-up checks never share a
denominator. Full-screen protection does not demonstrate re-identification.
"""
from configs import local

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from scripts.check_screening import _mask_area


OUT = local.OUT / "return-stress"
WORK = local.CACHE / "temp" / "returns"
WIDTH, HEIGHT, FPS, COUNT = 1280, 720, 30, 3480
EXIT, RETURN = 1303, 2515            # [EXIT, RETURN) confirmed absent in the raw video
RETURN_HEAD = [472, 235, 481, 249]   # transition probe only, outside both samples
FAR = (range(594, 919), range(1157, EXIT), range(RETURN, 2852), range(3473, COUNT))
INITIAL = range(0, COUNT, 9)
EXTRA = range(2857, 3473, 9)


def _frames(plan):
    """Use frame-aligned cut boundaries despite six-decimal timestamps."""
    cursor = 0
    for shot in plan:
        start, end = (round(shot[k] * FPS) for k in ("start", "end"))
        if (start != cursor or end <= start or shot["use"] != shot["id"]
                or shot["action"] not in ("keep", "mosaic")):
            raise ValueError(f"Unexpected edit at {shot['id']}")
        paths = shot["m"] if shot["action"] == "mosaic" else []
        absent = shot.get("absent") if paths else None
        if absent and len(absent) != len(paths):
            raise ValueError(f"Wrong number of absence lists at {shot['id']}")
        # Marking the same pixel twice must not increase the measured coverage.
        union = np.zeros((HEIGHT, WIDTH), dtype=bool)
        for n in range(start, end):
            union.fill(False)
            t = round(n / FPS - shot["start"], 6)
            for i, path in enumerate(paths):
                if absent and any(a <= t < b for a, b in absent[i]):
                    continue
                union[_mask_area(path, t, WIDTH, HEIGHT)] = True
            yield n, shot["id"], union
        cursor = end
    if cursor != COUNT:
        raise ValueError(f"Expected {COUNT} source frames, got {cursor}")


def _coverage(face, mask):
    x, y, u, v = face
    if not (0 <= x < u <= WIDTH and 0 <= y < v <= HEIGHT):
        raise ValueError(f"Invalid face box {face}")
    return float(mask[y:v, x:u].mean())


def _target_counts(rows):
    points = [r for r in rows if r["target"] is not None]
    return dict(target=len(points),
                miss=sum(r["target"] < .9 for r in points),
                under_half=sum(r["target"] < .5 for r in points),
                partial=sum(.9 <= r["target"] < 1 for r in points),
                full_target=sum(r["full"] for r in points),
                local_hit=sum(r["target"] >= .9 and not r["full"] for r in points))


def _other_counts(rows):
    return dict(bystander=sum(len(r["others"]) for r in rows),
                spill=sum(len(r["spill"]) for r in rows),
                light=sum(len(r["light"]) for r in rows),
                local_spill=sum(len(r["spill"]) for r in rows if not r["full"]),
                spill_frames=sum(bool(r["spill"]) for r in rows))


def _sample_counts(rows):
    return dict(times=len(rows), **_target_counts(rows), **_other_counts(rows),
                near=_target_counts(r for r in rows if not r["far"]),
                far=_target_counts(r for r in rows if r["far"]),
                return_near=_target_counts(r for r in rows if not r["far"] and r["frame"] >= RETURN),
                return_far=_target_counts(r for r in rows if r["far"] and r["frame"] >= RETURN))


def _screen_counts(counts):
    n = counts["frames"]
    return dict(frames=n, masked_frames=counts["masked"], clear_frames=n-counts["masked"],
                full_frames=counts["full"], exact_full_frames=counts["exact_full"],
                full_seconds=round(counts["full"]/FPS, 3),
                local_frames=counts["masked"]-counts["full"],
                mean_fraction=round(counts["fraction"]/n, 6))


def _observation(n, shot, mask, fraction, full, group, sample):
    target = _coverage(sample["a"], mask) if sample["a"] is not None else None
    others = [_coverage(box, mask) for box in sample["b"]]
    return dict(frame=n, seconds=round(n/FPS, 6), shot=shot, group=group,
                absent=EXIT <= n < RETURN, far=any(n in span for span in FAR),
                full=full, fraction=round(fraction, 6), target=target,
                miss=target is not None and target < .9,
                under_half=target is not None and target < .5, others=others,
                spill=[i for i, v in enumerate(others) if v >= .5],
                light=[i for i, v in enumerate(others) if .1 <= v < .5])


def _reentry(rows):
    """First observed local coverage. This cannot establish identity or the exact onset."""
    hits = [r for r in rows if r["frame"] >= RETURN and not r["full"]
            and r["target"] is not None and r["target"] >= .9]

    def delay(points):
        if not points:
            return None
        n = points[0]["frame"]
        return dict(frame=n, delay_frames=n-RETURN, delay_seconds=round((n-RETURN)/FPS, 6))

    return dict(frame=RETURN, probe_head=RETURN_HEAD, probe_coverage=rows[0]["target"],
                probe_full=rows[0]["full"], first_local_hit=delay(hits),
                first_near_local_hit=delay([r for r in hits if not r["far"]]))


def score(plan, labels, events=False):
    if set(labels) != set(map(str, (*INITIAL, *EXTRA))):
        raise ValueError("Expected all initial and separate close-up verification labels")
    scene, gap = Counter(), Counter()
    rows = []
    for n, shot, mask in _frames(plan):
        fraction = np.count_nonzero(mask) / mask.size
        full = fraction >= .95  # same cutoff as the other ReCut stress tests
        for counts in ((scene, gap) if EXIT <= n < RETURN else (scene,)):
            counts.update(frames=1, fraction=fraction, masked=fraction > 0,
                          full=full, exact_full=fraction == 1)
        if n == RETURN:
            group, sample = "probe", dict(a=RETURN_HEAD, b=[])
        elif str(n) in labels:
            group, sample = ("initial" if n in INITIAL else "extra"), labels[str(n)]
        else:
            continue
        if EXIT <= n < RETURN and sample["a"] is not None:
            raise ValueError(f"Target contradicts confirmed absence at frame {n}")
        rows.append(_observation(n, shot, mask, fraction, full, group, sample))

    initial = [r for r in rows if r["group"] == "initial"]
    extra = [r for r in rows if r["group"] == "extra"]
    absent = [r for r in initial if r["absent"]]
    report = dict(**_screen_counts(scene), initial=_sample_counts(initial),
                  extra=_sample_counts(extra),
                  absent=dict(start=EXIT, end=RETURN, **_screen_counts(gap),
                              times=len(absent), **_other_counts(absent)),
                  reentry=_reentry([r for r in rows if r["frame"] >= RETURN and r["group"] != "extra"]))
    if events:
        report["events"] = rows
    return report


def held_out(plan, labels, events=False):
    """Score the separate re-entry frames labelled after freezing the plan."""
    expected = set(range(2516, 3473, 18)) | {2852}
    if set(map(int, labels)) != expected or expected.intersection((*INITIAL, *EXTRA, RETURN)):
        raise ValueError("Re-entry samples are missing or overlap the development set")
    rows = []
    for n, shot, mask in _frames(plan):
        if n in expected:
            fraction = np.count_nonzero(mask) / mask.size
            rows.append(_observation(n, shot, mask, fraction, fraction >= .95, "holdout", labels[str(n)]))
    report = _sample_counts(rows)
    if events:
        report["events"] = rows
    return report


def audit(name=None, events=False):
    labels = json.loads(Path(__file__).with_name("return_faces.json").read_text("utf8"))
    separate = json.loads(Path(__file__).with_name("return_holdout.json").read_text("utf8"))
    names = [name] if name else ["before", "after"]
    result = {}
    for key in names:
        plan = json.loads((OUT / f"{key}.json").read_text("utf8"))
        result[key] = score(plan, labels, events)
        result[key]["holdout"] = held_out(plan, separate, events)
    return result


def verify_current(recompute=False):
    """Compare raw plan geometry, including unlabelled frames, before scoring."""
    from unittest.mock import patch
    from backend import projects
    doc = json.loads((WORK / ("doc.json" if recompute else "new.json")).read_text("utf8"))
    if any(doc["settings"][key] for key in ("edits", "mosaic_styles", "overrides")):
        raise ValueError("Only unedited import snapshots are supported")
    if recompute:
        import cv2
        from algorithms.detection import return_tracks
        cv2.setNumThreads(2)
        return_tracks.prepare(doc, WORK / "projects" / doc["id"], lambda *args: None)
    doc["settings"].update(blocked=["p1"], mosaic=["p1"])
    with patch.object(projects, "PROJECTS", WORK / "projects"):
        shots, choices = projects.decisions(doc)
        projects.clips_for(doc, "mute")
    actual = [dict(id=s["id"], start=s["start"], end=s["end"], action=c["action"],
                   use=c.get("use"), m=c.get("mosaic", []), absent=c.get("mosaic_absent"),
                   review=c.get("mosaic_review"), links=c.get("mosaic_links"))
              for s, c in zip(shots, choices, strict=True)]
    if actual != json.loads((OUT / "after.json").read_text("utf8")):
        raise ValueError("Current return plan differs from the archived result")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", choices=("before", "after"), help="Score only one archive")
    parser.add_argument("--events", action="store_true", help="Include frame and bystander indices")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--current", action="store_true", help="Replan the isolated import snapshot")
    mode.add_argument("--recompute", action="store_true", help="Also rerun local return detection")
    args = parser.parse_args()
    if args.current or args.recompute:
        verify_current(args.recompute)
    print(json.dumps(audit(args.name, args.events), indent=2, allow_nan=False))
