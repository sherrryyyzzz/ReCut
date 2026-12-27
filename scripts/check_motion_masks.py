"""Score the archived continuous-take test. No labels are used by ReCut.

Run with --current to recalculate from the local, isolated import snapshot.
The second set of labels was held back until the tracking logic was fixed.
"""
from configs import local

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

from scripts.check_screening import _mask_area


OUT = local.OUT / "motion-stress"
WORK = local.CACHE / "temp" / "move"
WIDTH, HEIGHT, FPS, COUNT = 1280, 720, 30, 2159


def current():
    from backend import projects
    doc = json.loads((WORK/"new.json").read_text("utf8"))
    assert not any(doc["settings"][key] for key in ("overrides", "edits", "mosaic_styles"))
    doc["settings"].update(blocked=["p1"], mosaic=["p1"])
    with patch.object(projects, "PROJECTS", WORK/"projects"):
        shots, choices = projects.decisions(doc)
    sources = {s["id"]:s for s in shots}
    return [dict(id=c["id"], use=c["use"], start=sources[c["id"]]["start"],
                 end=sources[c["id"]]["end"], m=c["mosaic"], absent=c.get("mosaic_absent"))
            for c in choices]


def coverage(face, mask):
    a,b,c,d = face
    y,x = mask
    return (max(0, min(c,x.stop)-max(a,x.start)) * max(0, min(d,y.stop)-max(b,y.start))
            / ((c-a)*(d-b)))


def score(plan, labels):
    assert len(plan)==9
    assert sorted(map(int,labels)) == list(range(0,COUNT,4))
    fields = ("times","target","miss","partial","partner","spill","light")
    groups = {key: Counter(dict.fromkeys(fields,0)) for key in ("initial","extra","all")}
    full = area = 0
    events = []
    for n in range(COUNT):
        index = n//240
        shot = plan[index]
        assert shot["id"] == shot["use"] == f"v1_s{index+1}"
        assert shot["start"] <= n/FPS < shot["end"]+1e-6
        assert len(shot["m"]) == 1 and not any(shot.get("absent") or [])
        mask = _mask_area(shot["m"][0],n/FPS-shot["start"],WIDTH,HEIGHT)
        fraction = (mask[0].stop-mask[0].start)*(mask[1].stop-mask[1].start)/(WIDTH*HEIGHT)
        full += fraction >= .95
        area += fraction
        if str(n) not in labels:
            continue
        sample = labels[str(n)]
        a = coverage(sample["a"],mask) if sample["a"] else None
        b = coverage(sample["b"],mask) if sample["b"] else None
        for group in (groups["extra" if n%8 else "initial"], groups["all"]):
            group["times"] += 1
            if a is not None:
                group["target"] += 1
                group["miss"] += a < .9
                group["partial"] += .9 <= a < 1
            if b is not None:
                group["partner"] += 1
                group["spill"] += b >= .5
                group["light"] += .1 <= b < .5
        if (a is not None and a < 1) or (b is not None and b >= .1):
            events.append(dict(frame=n,seconds=round(n/FPS,3),full=fraction>=.95,
                               target=round(a,4) if a is not None else None,
                               partner=round(b,4) if b is not None else None))
    return dict(**groups,full_frames=full,full_seconds=round(full/FPS,3),
                mean_fraction=round(area/COUNT,6),events=events)


def audit(replan=False):
    labels = json.loads(Path(__file__).with_name("motion_faces.json").read_text("utf8"))
    results = {}
    for name in ("before","after"):
        plan = json.loads((OUT/(name+".json")).read_text("utf8"))
        results[name] = score(plan,labels)
        if replan and name=="after":
            assert results[name] == score(current(),labels), "Current plan differs from archive"
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current",action="store_true")
    parser.add_argument("--events",action="store_true")
    args = parser.parse_args()
    report = audit(args.current)
    if not args.events:
        for item in report.values():
            item.pop("events")
    print(json.dumps(report,indent=2))

