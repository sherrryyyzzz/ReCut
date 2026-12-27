"""Read-only replay of both frozen decisions. Load the references only after replay."""
import json
from unittest.mock import patch

import cv2
from scripts import turn_meeting as tm
from scripts.blind_lock import verify, digest, WORK
from scripts.blind_meeting import director
from scripts.blind_online import ROOT, FOLDER
from scripts.blind_compare import evaluate


def audit():
    seal = tm.read(ROOT/"sealed.json")
    assert seal["freeze"] == verify()
    assert all(digest(ROOT/name)==h for name,h in seal["files"].items())
    assert all(digest(FOLDER/"raw"/(name+".mp4"))==h for name,h in seal["cameras"].items())
    proof = tm.read(ROOT/"reference-proof.json")
    assert proof["freeze"]==seal["freeze"] and proof["recorded"]<seal["exported"]
    assert proof["sha256"] == digest(ROOT/"labels.json") == digest(FOLDER/"reference.json")
    tm.WORK = WORK
    samples = {}
    for phase in ("before","after"):
        with director(phase):
            original = tm.dialogue._samples
            def observe(*args):
                for row in original(*args):
                    if phase=="after":
                        _,_,a,b,t,cams,main = row
                        center = round(t+(b-a)/2,6)
                        observation = {**cams,"v1":main}
                        assert samples.setdefault(center,observation)==observation
                    yield row
            doc = tm.load("seat",FOLDER)
            with patch.object(tm.dialogue,"_samples",observe):
                _,info = tm.edit(doc)
            sealed = tm.read(ROOT/(phase+".json"))
            assert all(info[key]==sealed[key] for key in ("blocked","plan","speakers","timeline"))
    labels = tm.read(ROOT/"labels.json")
    assert len(samples)==240
    for phase in ("before","after"):
        metrics = evaluate(labels,tm.read(ROOT/(phase+".json")))
        assert json.loads(json.dumps(metrics))==tm.read(ROOT/(phase+"-scores.json"))
        print(phase, "decision and score replay OK")
    for i,seat in enumerate("ABCD",1):
        key = "v"+str(i)
        frames = [cams for t,cams in samples.items() if any(a<=t<b for a,b in labels["spoken"][seat])]
        scores = [cams[key][0] for cams in frames if key in cams]
        print(seat, "solo centers",len(frames),"available",len(scores),
              "lip score > 0",sum(s>0 for s in scores),"max",round(max(scores,default=0.),3),
              "top lip score >=.36 & gap >=.10",
              sum(key in row and row[key][0]>=.36 and row[key][0]-max(
                  v[0] for k,v in row.items() if k!=key)>=.10 for row in frames))
    for folder in (ROOT,ROOT/"detail"):
        assert tm.read(folder/"validation.json")["ok"]
        assert all(tm.read(folder/(p+"-check.json"))["ok"] for p in ("before","after"))
    review = tm.read(ROOT/"detail/review-check.json")
    assert review["sha256"]==digest(ROOT/"detail/review.mp4")
    assert review["source"]==digest(ROOT/"detail/comparison.mp4")
    assert review["video"]["ok"] and review["audio"]["ok"]
    print("Seals, references and delivery checks OK")


if __name__ == "__main__":
    cv2.setNumThreads(2)
    audit()
