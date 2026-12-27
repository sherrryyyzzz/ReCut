"""Render the four independent no-mosaic meeting edits from the saved analysis.

Usage: runtime/python/python.exe -B -X utf8 scripts/avoid_meeting.py
The before folder was captured with the previous application version.
"""
import argparse
import copy
import json
import shutil
from collections import Counter
from time import perf_counter
from unittest.mock import patch

import cv2
from backend import projects
from algorithms.video import engine
from algorithms.optimization import speech_cuts
from configs import local
from scripts.check_field import EXAMPLE
from scripts.check_screening import check


OUT = local.OUT / "avoid-stress"
PEOPLE = ("p1", "p4", "p6", "p22")
WORK = local.CACHE / "temp/avoid"


def rescan():
    from algorithms.detection.faces import FaceIndex
    from algorithms.detection.reid import BodyIndex
    from algorithms.detection.body_models import BodyModels
    src = projects.get(EXAMPLE)
    folder = WORK / "fresh"
    (folder/"raw").mkdir(parents=True, exist_ok=True)
    sources = []
    for v in src["videos"]:
        shutil.copyfile(local.PROJECTS/EXAMPLE/v["source"], folder/v["source"])
        sources.append((v["id"], v["name"], v["role"], v["source"]))
    doc = projects.make("fresh", "会议避开复测")
    last, start = -.1, perf_counter()
    def progress(rate, msg):
        nonlocal last
        if rate > last+.025:
            last = rate
            print(round(perf_counter()-start, 2), msg, flush=True)
    projects.ingest(doc, sources, folder, FaceIndex(folder), progress,
                    bodies=BodyIndex(folder, BodyModels()))
    write(folder/"doc.json", doc)
    print("analysis", round(perf_counter()-start, 2), doc["sync_reports"], flush=True)


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def example(pid):
    doc = read(WORK/"fresh/doc.json")
    assert not any(doc["settings"].get(k) for k in ("edits", "overrides", "bindings", "dismissed"))
    shots = {s["id"]: s for s in doc["shots"]}
    for p, pos in zip(PEOPLE, (1, 4, 3, 14)):
        assert p in shots[f"v1_s{pos}"]["face_people"], "check person labels after reanalysis"
    doc["settings"].update(blocked=[pid], mosaic=[])
    return doc


def summary(doc):
    shots, plan = projects.decisions(doc)
    folder = projects.PROJECTS/doc["id"]
    with patch.object(speech_cuts, "refine", return_value=None), patch.object(speech_cuts, "advance", return_value=None):
        base_shots, base_plan = projects.decisions(doc)
    by_id = {s["id"]: s for s in shots}
    assert len(plan) == 20
    rows = []
    for pos, choice in enumerate(plan):
        row = copy.deepcopy(choice)
        shot = by_id[row["id"]]
        use = by_id.get(row["use"])
        assert row["action"] in ("keep", "replace", "skip", "crop") and not row.get("mosaic")
        lead = row.get("lead_in", 0.)
        tail = plan[pos+1].get("lead_in", 0.) if pos+1 < len(plan) else 0.
        row.update(start=round(shot["start"]-lead, 6), end=round(shot["end"]-tail, 6),
                   video=use["video"] if use else None,
                   source_start=round(use["start"]-lead, 6) if use else None,
                   source_end=round(use["end"]-tail, 6) if use else None)
        rows.append(row)
    cuts = Counter(c["action"] for c in rows)
    length = round(sum(c["end"]-c["start"] for c in rows if c["use"]), 6)
    return dict(duration=length, actions=cuts, rows=rows,
                unrefined=speech_cuts.measure(doc, base_shots, base_plan, folder),
                final=speech_cuts.measure(doc, shots, plan, folder))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def run(phase, ids, plans=False, verify=False):
    projects.PROJECTS = WORK
    folder = OUT / phase
    folder.mkdir(exist_ok=True, parents=True)
    for pid in ids:
        doc = example(pid)
        result = summary(doc)
        print(pid, result["actions"], result["duration"], flush=True)
        if phase == "after" and result["duration"] != 96:
            raise ValueError("Incomplete timeline")
        movie = folder / (pid + ".mp4")
        if not verify:
            write(folder / (pid + ".json"), result)
            if plans:
                continue
            clips = projects.clips_for(doc, "main")
            assert all("mosaic" not in c and c["audio"] for c in clips)
            t0 = perf_counter()
            engine.export_video(clips, movie, lambda *args: None)
            print("rendered", pid, round(perf_counter()-t0, 2), flush=True)
        report = check(doc, movie, "main")
        write(folder / (pid + "-check.json"), report)
        print("verified", pid, report["ok"], report["picture"]["checked_frames"],
              report["audio"].get("max_abs_offset_ms"), flush=True)
        if not report["ok"]:
            raise RuntimeError("See the screening report")
    if phase == "after" and not plans:
        stats = {pid: {v: read(OUT/v/(pid+".json"))["rows"] for v in ("before","after")}
                 for pid in PEOPLE if (OUT/"after"/(pid+"-check.json")).is_file()}
        if len(stats) == len(PEOPLE):
            (OUT/"stats.js").write_text("window.AVOID=" + json.dumps(stats, ensure_ascii=False,
                allow_nan=False) + ";\n", encoding="utf8")


if __name__ == "__main__":
    cv2.setNumThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", default="after", choices=("after", "trial"))
    parser.add_argument("--rescan", action="store_true", help="Analyze all five sources in scratch space")
    parser.add_argument("--people", nargs="+", default=PEOPLE, choices=PEOPLE)
    parser.add_argument("--plans", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.rescan:
        rescan()
    run(args.phase, args.people, args.plans, args.verify)
