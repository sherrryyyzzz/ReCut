"""Optional independent, low-resolution panel with isolated participant tiles."""
from datetime import datetime
import argparse
import json

import cv2
from scripts import turn_meeting as tm, turn_compare as tc, verify_turns
from scripts.blind_lock import verify, digest, OUT, WORK
from scripts.blind_meeting import director
from scripts.blind_compare import evaluate, moments


FOLDER = WORK/"online"
ROOT = OUT/"online"


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def run():
    lock = verify()
    ROOT.mkdir(exist_ok=True)
    source = tm.read(FOLDER/"source.json")
    assert source["duration"]==96 and source["credit"]
    hashes = {}
    for seat in "ABCD":
        f = FOLDER/"raw"/(seat+".mp4")
        cap = cv2.VideoCapture(str(f))
        assert cap.isOpened() and cap.get(5)==25 and cap.get(7)==2400
        cap.release()
        hashes[seat]=digest(f)
    tm.WORK,tm.FOLDER,tm.OUT = WORK,FOLDER,ROOT
    if not (FOLDER/"doc.json").exists():
        tm.scan("A")
    for phase in ("before","after"):
        print(stamp(),phase,flush=True)
        with director(phase):
            tm.run(phase,verify=(ROOT/(phase+"-check.json")).exists())
        assert tm.read(ROOT/(phase+"-check.json"))["ok"]
    assert verify()==lock
    outputs = {f.name:digest(f) for s in ("before","after")
               for f in (ROOT/(s+".mp4"),ROOT/(s+".json"))}
    seal = ROOT/"sealed.json"
    if not seal.exists():
        tm.write(seal,dict(freeze=lock,source=source,files=outputs,exported=stamp(),cameras=hashes))
    else:
        assert tm.read(seal)["files"]==outputs and tm.read(seal)["cameras"]==hashes


def grade():
    seal = tm.read(ROOT/"sealed.json")
    assert seal["freeze"]==verify()
    assert all(digest(ROOT/p)==v for p,v in seal["files"].items())
    reference = tm.read(ROOT/"reference-proof.json")
    assert reference["recorded"]<seal["exported"] and reference["freeze"]==seal["freeze"]
    assert reference["sha256"]==digest(FOLDER/"reference.json")
    source = seal["source"]
    labels = tm.read(FOLDER/"reference.json")
    assert labels["duration"]==source["duration"]
    tm.write(ROOT/"labels.json",labels)
    credit = "FOSDEM    ·    "+source["license"]+"    ·    线上圆桌，节选、裁切及重剪"
    data = dict(fps=30,blind=True,online=credit,labels=labels)
    for phase in ("before","after"):
        info = tm.read(ROOT/(phase+".json"))
        scores = evaluate(labels,info)
        tm.write(ROOT/(phase+"-scores.json"),scores)
        data[phase] = dict(scores=scores,**{k:info[k] for k in ("timeline","blocked","speakers")})
        print(phase, scores["speaker"],scores["rare"],scores["full_reactions"],scores["brief_hits"])
    encoded = json.dumps(data,ensure_ascii=False,allow_nan=False)
    (ROOT/"stats.js").write_text("window.DIALOGUE="+encoded+";\n",encoding="utf8")
    cuts,diff = moments(data)
    tm.write(ROOT/"evaluation.json",dict(highlights=cuts,differences_s=diff,scored=stamp(),
                                      labels_sha256=digest(FOLDER/"reference.json")))
    tc.render(ROOT,data,source,False)
    tc.highlights(source["credit"],cuts,ROOT)
    assert verify_turns.verify(ROOT,FOLDER/"raw/A.mp4",2880,False,cuts)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grade",action="store_true")
    cv2.setNumThreads(2)
    if parser.parse_args().grade:
        grade()
    else:
        run()
