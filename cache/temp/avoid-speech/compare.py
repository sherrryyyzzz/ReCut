"""Compare the speech pass on an identical set of already-screened choices.
Run from ReCut with runtime/python/python.exe -B -X utf8 cache/temp/avoid-speech/compare.py.
No source project or media writes.
"""
from copy import deepcopy
from pathlib import Path
import json
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import cv2
from configs import local
from backend import projects
from algorithms.optimization import foreground, speech_cuts

cv2.setNumThreads(1)
projects.PROJECTS = local.CACHE / "temp/avoid"
doc = json.loads((projects.PROJECTS / "fresh/doc.json").read_text(encoding="utf8"))
folder = projects.PROJECTS / doc["id"]
results = {}
for pid in ("p1", "p4", "p6", "p22"):
    data = deepcopy(doc)
    data["settings"].update(blocked=[pid], mosaic=[])
    with patch.object(speech_cuts, "refine", return_value=None), patch.object(
            foreground, "frame_choices", return_value=None):
        shots, old = projects.decisions(data)
    new = deepcopy(old)
    speech_cuts.refine(data, shots, new, folder)
    for plan in old, new:
        if not data["settings"].get("disable_foreground"):
            foreground.frame_choices(shots, plan)
    before = speech_cuts.measure(data, shots, old, folder)
    after = speech_cuts.measure(data, shots, new, folder)
    index = {s["id"]: s for s in shots}
    changes = [(index[a["id"]]["start"], a["use"], b["use"])
               for a, b in zip(old, new) if a["use"] != b["use"]]
    results[pid] = dict(before=before, after=after, changes=changes)
    print(pid, [(m["cuts"], m["speech_cuts"], m["longest"], m["gaps"])
                 for m in (before, after)], changes, flush=True)
Path(__file__).with_name("metrics.json").write_text(
    json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8")
