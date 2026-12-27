"""Replay the old Open Hardware development example with the two locked directors."""
import json
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cv2

from algorithms.video import engine
from scripts import turn_compare as tc, turn_meeting as tm, verify_turns
from scripts.independent_lock import WORK, OUT, director, digest, verify
from scripts.score_turns import score, recognition


ORIGINAL = WORK.parent / "blind/online"
TEMP = WORK / "old"
FOLDER = TEMP / "online"
DEST = OUT / "development"


def prepare():
    """Keep all intermediate scans, thumbnails and exports separate from the original."""
    DEST.mkdir(exist_ok=True)
    FOLDER.mkdir(parents=True, exist_ok=True)
    engine.TEMP = TEMP
    tm.WORK = TEMP
    for sub in ("raw", "hq", "proxy"):
        (FOLDER/sub).mkdir(exist_ok=True)
        for path in (ORIGINAL/sub).glob("*.mp4"):
            target = FOLDER/sub/path.name
            if not target.exists() or digest(target) != digest(path):
                shutil.copyfile(path,target)
    shutil.copyfile(ORIGINAL/"doc.json",FOLDER/"doc.json")
    proof = tm.read(ORIGINAL/"hq/verification.json")
    assert proof["checked"] == 7200
    assert all(digest(FOLDER/"hq"/(s+".mp4")) == h for s,h in proof["verified"].items())
    return proof


def render_phase(phase,proof,credit):
    doc = tm.load("seat",FOLDER)
    _,low = tm.edit(doc)
    low["interrupted"] = tm.interrupted(doc)
    assert low["blocked"] == "A" and low["timeline"][-1]["end"] == 96
    assert all(row["agent"] in ("B","C","D") and
               all(abs(row[prefix+k]-row[k]) < .001
                   for prefix in ("master_","source_") for k in ("start","end"))
               for row in low["timeline"])
    # The same-seat crops are used for rendering only. Recheck every decision.
    high = tm.load("seat",FOLDER)
    for v in high["videos"]:
        if v["role"] == "alt":
            v["source"] = "hq/"+v["name"]
    clips,info = tm.edit(high)
    assert all(low[k]==info[k] for k in ("plan","speakers","blocked","timeline"))
    tm.write(DEST/(phase+".json"),low)
    target = DEST/(phase+".mp4")
    tmp = TEMP/(phase+".mp4")
    engine.export_video(clips,tmp,lambda *args:None)
    cmd = [*engine._base(),"-loglevel","error",*engine._input(tmp),"-map","0","-c","copy",
           "-metadata","comment="+credit,"-movflags","+faststart",str(target)]
    subprocess.run(cmd,cwd=TEMP,env=engine._child_env(),creationflags=engine._FLAGS,
                   timeout=180,check=True)
    check = tm.check(high,target,"main")
    check["same_seat_detail_source_frames"] = sum(
        max(0,min(b,round(row["end"]*25))-max(a,round(row["start"]*25)))
        for row in low["timeline"]
        for a,b in proof["mapping"]["seats"][row["agent"]]["intervals"])
    tm.write(DEST/(phase+"-check.json"),check)
    assert check["ok"] and check["picture"]["checked_frames"] == 2880
    print(phase,"verified",check["picture"]["checked_frames"],flush=True)
    return low


def comparison(data,credit):
    # Reuse the standard geometry and live seat labels. Identify this replay
    # independently so that its annotations cannot be read as held-out results.
    with TemporaryDirectory(dir=TEMP) as tmp:
        folder = TEMP / tmp
        graph = tc.graph(folder,data,False)
        titles = {
            "线上盲测   /   低清反应与接话": "旧片调优回放   /   口型缺失与动作收尾",
            "口型信号缺失测试单独计分，本片使用原始画面": "本片参与调优   ·   不计入本轮盲测",
            "独立估计": "原片估计",
        }
        for path in folder.glob("item*.txt"):
            value = path.read_text("utf8")
            if value in titles:
                path.write_text(titles.pop(value),encoding="utf8")
        assert not titles
        (folder/"filter.txt").write_text(graph,encoding="utf8")
        cmd = [*engine._base(),"-loglevel","error","-xerror","-filter_complex_threads","1",
               *engine._input(DEST/"before.mp4"),*engine._input(DEST/"after.mp4"),
               "-filter_complex_script","filter.txt","-map","[v]","-map","1:a:0","-r","30",
               *engine._H264,"-crf","17","-c:a","copy","-metadata","comment="+credit,
               "-movflags","+faststart",str(DEST/"comparison.mp4")]
        subprocess.run(cmd,cwd=folder,env=engine._child_env(),creationflags=engine._FLAGS,
                       timeout=360,check=True)


def main():
    cv2.setNumThreads(1)
    lock = verify()
    proof = prepare()
    credit = tm.read(ORIGINAL/"source.json")["credit"]+" / same-camera resolution conform / tuning replay"
    rendered = {}
    for phase in ("before","after"):
        with director(phase):
            rendered[phase] = render_phase(phase,proof,credit)
    labels = tm.read(ORIGINAL/"reference.json")
    reference = tm.read(OUT/"development.json")["online"]
    data = dict(online="FOSDEM 2022   ·   Open Hardware Panel   ·   CC BY 2.0 BE   ·   同机位大窗回填",
                labels=labels)
    for phase,info in rendered.items():
        scores = score(labels,info)
        scores["interrupted"] = recognition(labels["exclusive"],info["interrupted"])
        assert json.loads(json.dumps(scores)) == reference[phase]
        data[phase] = dict(scores=scores, **{k:info[k] for k in ("timeline","speakers","blocked")})
        tm.write(DEST/(phase+"-scores.json"),scores)
        print(phase,"scores reproduced",scores["speaker"],scores["matched_pct"],flush=True)
    comparison(data,credit)
    assert verify_turns.verify(DEST,FOLDER/"raw/A.mp4",2880,False,None)
    assert verify() == lock
    tm.write(DEST/"replay.json",dict(tuning=True,held_out=False,credit=credit,freeze=lock,
             labels_sha256=digest(ORIGINAL/"reference.json"),reproduced=True,
             files={p.name:digest(p) for p in DEST.glob("*.mp4")}))


if __name__=="__main__":
    main()
