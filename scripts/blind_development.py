"""Replay old tuning examples independently of the sealed unseen meeting."""
import subprocess

import cv2
from scripts.blind_lock import verify, WORK, OUT
from scripts import dialogue_meeting as dm, turn_meeting as tm
from scripts import dialogue_compare as dc, turn_compare as tc
from scripts import blind_meeting as bm
from scripts.score_turns import score
from algorithms.video import engine


def replay(panel):
    run = "dialogue/meeting" if panel else "turns/session"
    folder = WORK.parent/run
    tm.WORK = folder.parent
    root = OUT/("panel" if panel else "rare")
    root.mkdir(exist_ok=True)
    original = dm.OUT if panel else tc.OUT
    data = dict(labels=tm.read(original/"labels.json"))
    credit = dm.CREDIT if panel else tm.read(folder/"source.json")["credit"]
    for phase in ("before","after"):
        with bm.director(phase):
            doc = tm.load("seat",folder)
            clips,info = tm.edit(doc)
            if panel:
                for v in doc["videos"]:
                    if v["role"]=="alt":
                        v["source"]="hq/"+v["name"]
                _,plan,clips,shots = dm.describe(doc)
                assert shots==info["timeline"] and plan==info["plan"]
            assert all(row["agent"]!="A" for row in info["timeline"])
            m = score(data["labels"],info)
            snapshot = tm.read(OUT/"development.json")[run][phase]
            assert all(m[k]==snapshot[k] for k in ("matched_pct","speaker","full_reactions","brief"))
            data[phase] = dict(scores=m,**{k:info[k] for k in ("timeline","blocked","speakers")})
            tmp = WORK/(root.name+"-"+phase+".mp4")
            target = root/(phase+".mp4")
            engine.export_video(clips,tmp,lambda *args:None)
            args = [*engine._base(),"-loglevel","error","-i",str(tmp),"-map","0","-c","copy",
                    "-metadata","comment="+credit,"-movflags","+faststart",str(target)]
            subprocess.run(args,env=engine._child_env(),creationflags=engine._FLAGS,check=True)
            result = tm.check(doc,target,"main")
            tm.write(root/(phase+"-check.json"),result)
            tm.write(root/(phase+".json"),info)
            print(run,phase,result["ok"],flush=True)
            assert result["ok"]
    if panel:
        dc.OUT = root
        dc.compare(data)
    else:
        tc.render(root,data,tm.read(folder/"source.json"),False)
    cap = cv2.VideoCapture(str(root/"comparison.mp4"))
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    assert n==data["labels"]["duration"]*30


if __name__=="__main__":
    cv2.setNumThreads(2)
    verify()
    replay(True)
    replay(False)
