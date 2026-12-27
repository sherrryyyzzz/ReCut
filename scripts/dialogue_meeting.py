"""Unmasked FOSDEM 2022 panel benchmark. The director never reads the evaluation labels."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import json
import subprocess
import time
from unittest.mock import patch

import cv2
from configs import local
from algorithms.video import engine
from backend import projects
from scripts.check_screening import check

WORK = local.CACHE/"temp/dialogue"
ASSETS = WORK/"spare"
OUT = local.OUT/"dialogue-stress"
FOLDER = WORK/"meeting"
SEATS = "ABCD"
SECONDS = 96
CREDIT = ("FOSDEM 2022 / Knowledge management communities panel / Paul Girard, "
          "Damien Goutte-Gattat, Lozana Rossenova, Dragan Espenschied / "
          "https://archive.fosdem.org/2022/schedule/event/open_research_knowledge_management_panel/ "
          "/ CC BY 2.0 BE https://creativecommons.org/licenses/by/2.0/be/ "
          "/ ReCut excerpt 09:55-11:31, crops and new edit")


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def prepare():
    """Each uncut seat camera carries the same time-synchronous original meeting mix."""
    folder = FOLDER/"raw"
    folder.mkdir(parents=True, exist_ok=True)
    for i, seat in enumerate(SEATS):
        name = ASSETS/"panel96-cfr.mp4"
        out = folder/(seat+".mp4")
        if not name.exists():
            raise ValueError(f"Need {name}")
        args = [*engine._base(), "-loglevel", "error", "-threads", "2", "-i", str(name),
                "-t", str(SECONDS), "-map","0:v","-map","0:a",
                "-vf",f"crop=112:86:1146:{126+124*i},scale=640:480:flags=lanczos,setsar=1",
                *engine._H264, "-crf","15","-g","50",*engine._AAC,"-movflags","+faststart",str(out)]
        subprocess.run(args, cwd=local.ROOT, env=engine._child_env(), creationflags=engine._FLAGS,
                       check=True, timeout=120)
        cap = cv2.VideoCapture(str(out))
        assert cap.get(5)==25 and cap.get(7)==SECONDS*25
        cap.release()
        print("ready", seat, out, flush=True)


def scan(primary):
    from algorithms.detection.faces import FaceIndex
    from algorithms.detection.reid import BodyIndex
    from algorithms.detection.body_models import BodyModels
    sources = [(f"v{n+1}", seat+".mp4", "main" if seat==primary else "alt", "raw/"+seat+".mp4")
               for n,seat in enumerate([primary]+[x for x in SEATS if x!=primary])]
    doc = projects.make(FOLDER.name, "多人对话压力测试")
    started = time.monotonic()
    high = -.1
    def report(rate, message):
        nonlocal high
        if rate >= high+.035 or rate>.997:
            high = rate
            print(round(time.monotonic()-started, 1), message, flush=True)
    projects.ingest(doc, sources, FOLDER, FaceIndex(FOLDER), report,
                    bodies=BodyIndex(FOLDER, BodyModels()))
    write(FOLDER/"doc.json", doc)
    print("analysis", round(time.monotonic()-started, 2), doc["sync_reports"], flush=True)
    for s in doc["shots"]:
        print(s["id"], s["start"], s["people"], s.get("paired"), flush=True)


def load(pid,folder=FOLDER):
    original = read(folder/"doc.json")
    assert not any(original["settings"].get(key) for key in ("edits","overrides","bindings","dismissed"))
    # This fixed webcam is the withdrawn participant's entire feed. Annotate
    # that fact once, never the speaking periods or the alternate choices.
    # The original scan stays on disk, including partial profile detections.
    if pid == "seat":
        pid = "m1"
        original["settings"]["labels"][pid] = "固定主机位"
        for s in original["shots"]:
            if s["role"] == "main":
                for key in ("people","face_people"):
                    if key in s and pid not in s[key]:
                        s[key] = s[key]+[pid]
    original["settings"].update(blocked=[pid], mosaic=[])
    return original


def describe(doc):
    shots, plan = projects.decisions(doc)
    clips = projects.clips_for(doc, "main")
    timeline = []
    clock = 0.
    for c in clips:
        assert not c.get("mosaic") and c.get("audio") and c.get("duration")
        start = round(clock, 6)
        clock = round(clock+c["duration"],6)
        timeline.append(dict(start=start, end=clock, agent=Path(c["source"]).stem,
                             source_start=c["start"], source_end=c["end"],
                             master_start=c["audio"]["start"], master_end=c["audio"]["end"]))
    return shots, plan, clips, timeline


def run(variant, pid, plans=False, verify=False):
    from algorithms.optimization import dialogue
    OUT.mkdir(parents=True, exist_ok=True)
    projects.PROJECTS = WORK
    doc = load(pid)
    primary = Path(doc["videos"][0]["source"]).stem
    filename = OUT/(variant+".mp4")
    # Identical scan, existing selection, continuity and audio logic in both arms.
    estimates = {}
    clocks = {s["id"]:s["start"] for s in doc["shots"]}
    cameras = {v["id"]:Path(v["source"]).stem for v in doc["videos"]}
    choose = dialogue._choose
    def record(beats):
        for row, _, a, b, _, who, *_ in beats:
            t = clocks[row["id"]]
            start = round(t+a,6)
            seat = cameras.get(who,primary if who=="" else None)
            estimates[start] = dict(start=start,end=round(t+b,6),agent=seat)
        return choose(beats)
    with ExitStack() as stack:
        if variant=="before":
            stack.enter_context(patch.object(dialogue,"direct",return_value=None))
        else:
            stack.enter_context(patch.object(dialogue,"_choose",record))
        t0 = time.monotonic()
        shots, plan, clips, rows = describe(doc)
        print("planning",round(time.monotonic()-t0,2), flush=True)
        print("timeline", [(r["start"],r["agent"]) for r in rows], flush=True)
        print("gaps", [r["id"] for r in plan if not r["use"]], flush=True)
        result = dict(blocked=primary, pid=pid, timeline=rows, plan=plan,
                      speakers=[estimates[t] for t in sorted(estimates)])
        if plans:
            write(WORK/(variant+"-plan.json"), result)
            return
        assert rows[-1]["end"] == SECONDS
        assert all(r["agent"]!=primary and abs(r["start"]-r["master_start"]) < .001
                   and abs(r["source_start"]-r["start"]) < .001 for r in rows)
        # Only after the edit has been locked, conform to the corresponding
        # same-camera images. The detector and planner still read the proxies.
        for video in doc["videos"]:
            if video["role"] == "alt":
                source = "hq/"+video["name"]
                assert (FOLDER/source).is_file()
                video["source"] = source
        _, conformed, clips, check_rows = describe(doc)
        assert rows == check_rows and plan == conformed
        result["picture_source"] = "same-seat conform"
        if not verify:
            if variant=="before" and filename.exists():
                raise ValueError("Baseline already archived")
            t0 = time.monotonic()
            raw = WORK/(variant+"-raw.mp4")
            engine.export_video(clips, raw, lambda *args: None)
            args = [*engine._base(),"-loglevel","error","-i",str(raw),"-map","0",
                    "-c","copy","-metadata","comment="+CREDIT,"-movflags","+faststart",str(filename)]
            subprocess.run(args, cwd=local.ROOT, env=engine._child_env(),
                           creationflags=engine._FLAGS,check=True,timeout=60)
            print("render",round(time.monotonic()-t0,2), flush=True)
            write(OUT/(variant+".json"),result)
        else:
            assert rows==read(OUT/(variant+".json"))["timeline"]
        report = check(doc,filename,"main")
        write(OUT/(variant+"-check.json"),report)
        print("check",report["ok"],report["picture"]["checked_frames"],report["audio"]["max_abs_offset_ms"])
        assert report["ok"]


if __name__=="__main__":
    cv2.setNumThreads(2)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--scan",choices=list(SEATS))
    parser.add_argument("--variant", choices=("before","after"))
    parser.add_argument("--pid",default="seat")
    parser.add_argument("--plans",action="store_true")
    parser.add_argument("--verify",action="store_true")
    opts=parser.parse_args()
    if opts.prepare:
        prepare()
    if opts.scan:
        scan(opts.scan)
    if opts.variant:
        run(opts.variant,opts.pid,opts.plans,opts.verify)
