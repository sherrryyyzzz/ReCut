"""Evaluate a five-input test case. Labels below never enter ingest or planning."""
from configs import local
from backend import projects
import argparse
from collections import Counter
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np

EXAMPLE = "a5df1be33a90497c"
SCREEN = local.OUT / f"Recut-{EXAMPLE}-bd60906f.mp4"
# Editorial input from seven synchronized cameras. Times relative to the input.
CUTS = [0,4,10.2,14.8,19.2,24,29.6,34.8,38.4,43.2,48.4,53.6,58.2,
        62.6,67.4,73,78.2,82.2,86.8,90.8,96]
# Independent presence labels, established visually before running the edit.
TARGET = [(4,14.8),(24,34.8),(38.4,48.4),(58.2,62.6),(67.4,73),(82.2,90.8)]
OFFSETS = [1.6,3.2,.6,2.]
HZ = 25


def select(doc):
    """One user choice: the prominent face in the first cream-shirt close-up."""
    view = next(s for s in doc["shots"] if s["role"]=="main" and s["start"] <= 12 < s["end"])
    person = max(view["observed"],key=lambda k:len(view["observed"][k]))
    doc["settings"]["blocked"] = [person]
    return person


def measure(doc, verbose=False):
    shots,plan = projects.decisions(doc)
    by_id = {s["id"]:s for s in shots}
    truth = np.zeros(96*HZ,bool)
    for lo,hi in TARGET:
        truth[round(lo*HZ):round(hi*HZ)] = True
    edited = np.zeros_like(truth)
    visible = truth.copy()
    detected = np.zeros_like(truth)
    retained = np.zeros_like(truth)
    people = set(doc["settings"]["blocked"])
    cameras = Counter()
    risks = Counter()
    seconds_by_reason = Counter()
    phase = []
    seen_ids = set()
    duration = 0
    # Labels cover identifiable appearances. A possible partial head in the
    # corner of R (v2 and several v1 shots) is checked separately below.
    # v5 is an unsafe alternative once the participant enters.
    corner_views = 0
    framed = 0
    foreground = 0
    for choice in plan:
        s = by_id[choice["id"]]
        hit = bool(people.intersection(s["people"]))
        reason = ("track" if hit else s["guard_reason"] if s.get("guard_reason")
                  else "group" if s.get("guard") else "review" if s.get("hold") else "none")
        risks[reason] += 1
        span = slice(round(s["start"]*HZ),round(s["end"]*HZ))
        detected[span] = hit
        if choice["action"]!="keep":
            edited[span] = True
            visible[span] = False
        alt = by_id.get(choice["use"])
        if choice["action"]!="keep":
            seconds_by_reason[reason]+=int(truth[span].sum())
        if alt:
            seen_ids.add(alt["id"])
            crops_edge = bool((choice.get("crop") or {}).get("foreground"))
            foreground += int(crops_edge)
            if alt["video"]=="v2" or (alt["video"]=="v1" and
                    any(abs(s["start"]-t)<.041 for t in (19.2,48.4,73))):
                corner_views += 1
                framed += int(crops_edge)
            camera_number=int(alt["video"][1:])-1
            clock = OFFSETS[camera_number-1] if camera_number else 0.
            phase.extend((abs(alt[k]-s[k]-clock) for k in ("start","end")))
            duration += alt["end"]-alt["start"]
            cameras[alt["video"]] += 1
            retained[span] = True
            if alt["video"]=="v5":
                visible[span] = True  # conservative unsafe-standby check
        if verbose:
            print(s["id"],s["start"],s["end"],s["cut"],s["face_people"],reason,
                  choice["use"],[c["id"] for c in choice["candidates"]],choice["reason"])
    def sec(mask):return round(float(mask.sum())/HZ,3)
    hard = [s["start"] for s in shots if s["role"]=="main" and s["cut"]=="hard"]
    offsets = [row.get("offset") for row in doc["sync_reports"]]
    return dict(target=list(people),length=round(duration,3),slots=len(plan),
                cuts=len(hard),matched_cuts=sum(any(abs(c-t)<.041 for t in hard) for c in CUTS[1:-1]),
                offsets=offsets,matched_windows=[r.get("matched",0) for r in doc["sync_reports"]],
                ids=len(doc["people"]),face_ids=sum(x["id"].startswith("p") for x in doc["people"]),
                max_selected_phase_ms=round(1000*max(phase,default=0.),3),
                seconds_by_reason={k:v/HZ for k,v in seconds_by_reason.items()},
                foreground_shots=foreground,corner_views=corner_views,framed_corners=framed,
                merged=sum(len(s.get("joined_fragments",())) for s in shots),
                reviews_in_cut=sum(b["method"]=="review" for s in shots if s["id"] in seen_ids
                                   for b in s.get("bodies",())),
                reviews=sum(b["method"]=="review" for s in shots for b in s.get("bodies",())),
                decisions=dict(Counter(c["action"] for c in plan)),cameras=dict(cameras),reasons=dict(risks),
                marked_seconds=sec(truth),track_hit_shot_seconds=sec(truth&detected),
                missed_main_seconds=sec(truth&~edited),remaining_seconds=sec(visible),
                unnecessary_seconds=sec(~truth&edited),omitted_seconds=sec(~retained),
                continuity=projects.public(doc)["continuity"]["edited"])


def rerun():
    from algorithms.detection.faces import FaceIndex
    from algorithms.detection.body_models import BodyModels
    from algorithms.detection.reid import BodyIndex
    src = projects.get(EXAMPLE)
    inputs = [(v["id"],v["name"],v["role"],str(local.PROJECTS/EXAMPLE/v["source"]))
              for v in src["videos"]]
    with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as tmp:
        folder = Path(tmp)
        doc = projects.make("test","test")
        projects.ingest(doc,inputs,folder,FaceIndex(folder),lambda *_:None,
                        bodies=BodyIndex(folder,BodyModels()))
        select(doc)
        return doc


if __name__=="__main__":
    cv2.setNumThreads(2)
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--rerun",action="store_true")
    source.add_argument("--audit",action="store_true",help="inspect every frame of the saved screening using the original project")
    parser.add_argument("--verbose",action="store_true")
    parser.add_argument("--check",action="store_true", help="assert the unchanged sample's safety and timing labels")
    args = parser.parse_args()
    doc = rerun() if args.rerun else projects.get(EXAMPLE)
    stats = measure(doc,args.verbose)
    if args.audit:
        if (doc.get("rev")!=doc.get("screen_revision") or doc["settings"]["blocked"]!=["p6"]):
            parser.error("放映版与当前工程不一致，请通过工作台重新导出、复检。")
        from algorithms.video.privacy import inspect_video
        import sys
        def progress(fraction, message):
            step = int(fraction*10)
            if step>progress.step:
                print(message,file=sys.stderr,flush=True)
                progress.step = step
        progress.step = -1
        stats["audit"] = inspect_video(SCREEN,doc,local.PROJECTS/EXAMPLE,
                                       projects.decisions(doc)[1],projects.clips_for(doc,"main"),progress)
    print(json.dumps(stats,indent=2,ensure_ascii=False))
    if args.audit and stats["audit"]["status"] in {"incomplete","limited"}:
        raise SystemExit(2)
    if args.check:
        assert len(stats["offsets"])==4 and all(x is not None and abs(x-y)<=.04
            for x,y in zip(stats["offsets"],OFFSETS))
        assert abs(stats["length"]-96)<.04
        assert stats["max_selected_phase_ms"] <= 40
        assert stats["remaining_seconds"]==stats["omitted_seconds"]==0
        assert stats["corner_views"]==stats["framed_corners"]
        assert stats["matched_cuts"]==len(CUTS)-2 and stats["unnecessary_seconds"]==0
        assert not any(doc["settings"].get(k) for k in ("edits","bindings","overrides"))
