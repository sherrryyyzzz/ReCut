"""Unmasked close-up stress test on a shared recording clock. No reference labels read."""
import argparse
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import cv2
from algorithms.video import engine
from algorithms.optimization import dialogue
from backend import projects
from configs import local
from scripts.dialogue_meeting import load, describe, read, write
from scripts.check_screening import check

WORK = local.CACHE / "temp/turns"
FOLDER = WORK / "session"
OUT = local.OUT / "turn-stress"


def encode(inputs,filters,out,seconds):
    args = [*engine._base(),"-loglevel","error",*inputs,"-t",str(seconds),
            *filters,*engine._H264,"-crf","15","-g","50",*engine._AAC,
            "-movflags","+faststart",str(out)]
    subprocess.run(args,cwd=local.ROOT,env=engine._child_env(),creationflags=engine._FLAGS,
                   check=True,timeout=240)
    v = cv2.VideoCapture(str(out))
    assert v.get(5)==25 and v.get(7)==seconds*25,(out,v.get(5),v.get(7))
    v.release()


def prepare(studio,only=None):
    raw = FOLDER/"raw"
    raw.mkdir(parents=True,exist_ok=True)
    if studio:
        src = WORK/"other"
        duration = 84
        credit = ("M.M.E. Hendrikse, G. Grimm, G. Llorach & V. Hohmann, 2018 / "
                  "Audiovisual recordings of acted casual conversations between four speakers in German "
                  "/ Story 6 / https://doi.org/10.5281/zenodo.1203198 / "
                  "https://creativecommons.org/licenses/by-nc/4.0/ / excerpt, crop, mix and new edit")
    else:
        src = WORK/"ami/ES2003a"
        duration = 80
        credit = ("AMI Meeting Corpus / ES2003a / https://groups.inf.ed.ac.uk/ami/corpus/ "
                  "/ https://creativecommons.org/licenses/by/4.0/ / excerpt and new edit with original mix")
    for n,seat in enumerate("ABCD"):
        if only and seat!=only:
            continue
        video = src/("Story6_small.avi" if studio else f"Closeup{(1,4,2,3)[n]}.avi")
        sound = src/("Story6.flac" if studio else "mix.wav")
        vf = f"crop=480:360:{480*n}:132,setsar=1" if studio else "scale=528:432:flags=lanczos,setsar=1"
        vf += ",settb=1/25,setpts=N,fps=25"
        af = ["-af","pan=mono|c0=0.90*c0+0.90*c1+0.90*c2+0.90*c3"] if studio else []
        encode(["-threads","2","-i",str(video),"-i",str(sound)],
               ["-map","0:v","-map","1:a","-vf",vf,*af],raw/(seat+".mp4"),duration)
    write(FOLDER/"source.json",dict(duration=duration,credit=credit))


def scan(blocked,stream=False):
    from algorithms.detection.faces import FaceIndex
    sources = [(f"v{i}",s+".mp4","main" if s==blocked else "alt","raw/"+s+".mp4")
               for i,s in enumerate(blocked+"ABCD".replace(blocked,""),1)]
    doc = projects.make(FOLDER.name,"会议插话与反应")
    start = time.monotonic()
    last = -1.
    def report(rate,message):
        nonlocal last
        if rate-last > .055 or rate > .998:
            print(round(time.monotonic()-start,1),message,flush=True)
            last = rate
    # These are known single-seat cameras. Only face tracks are used for motion.
    analyze = projects.analyze
    def available(path,*args,**kwargs):
        if stream:
            seat = path.stem
            src = WORK/"ami/ES2003a"
            marker = src/f"Closeup{(1,4,2,3)['ABCD'.index(seat)]}.json"
            print("waiting for recorded media",seat,flush=True)
            while not (marker.exists() and (src/"mix.wav").exists()):
                if time.monotonic()-start > 1800:
                    raise TimeoutError(seat)
                time.sleep(3)
            prepare(False,seat)
        return analyze(path,*args,**kwargs)
    FOLDER.mkdir(parents=True,exist_ok=True)
    with patch.object(projects,"analyze",available):
        projects.ingest(doc,sources,FOLDER,FaceIndex(FOLDER),report)
    print("scan",round(time.monotonic()-start,2),doc["sync_reports"],flush=True)
    write(FOLDER/"doc.json",doc)


def edit(doc):
    projects.PROJECTS = WORK
    clocks = {s["id"]:s["start"] for s in doc["shots"]}
    cameras = {v["id"]:Path(v["source"]).stem for v in doc["videos"]}
    primary = cameras[doc["videos"][0]["id"]]
    estimates = {}
    choose = dialogue._choose
    def record(beats):
        for row, _, a, b, _, who, *_ in beats:
            t = clocks[row["id"]]
            start = round(t+a,6)
            seat = cameras.get(who,primary if who=="" else None)
            estimates[start] = dict(start=start,end=round(t+b,6),agent=seat)
        return choose(beats)
    with patch.object(dialogue,"_choose",record):
        start = time.monotonic()
        _,plan,clips,rows = describe(doc)
        seconds = round(time.monotonic()-start,2)
    print("plan",seconds,[(r["start"],r["agent"]) for i,r in enumerate(rows)
                          if not i or r["agent"]!=rows[i-1]["agent"]],flush=True)
    info = dict(blocked=primary,plan=plan,timeline=rows,planning_s=seconds,
                speakers=[estimates[t] for t in sorted(estimates)])
    return clips,info


def interrupted(doc):
    """Withhold lip evidence for 3.2 s, rotate four offsets to cover every instant.

    Keep all clocks, voice similarity, face confidence and listener motion. Use
    each prediction only in the fold where the lip evidence was missing.
    """
    original = dialogue._samples
    held_out = []
    def phase(t):
        return int(round(t,5)/3.2+1.e-6)%4
    def suppress(group,signals):
        for row,pool,a,b,t,evidence,main in original(group,signals):
            if phase(t+(b-a)/2) == offset:
                evidence = {cam:(0.,r,q) for cam,(_,r,q) in evidence.items()}
                main = (0.,main[1],main[2])
            yield row,pool,a,b,t,evidence,main
    for offset in range(4):
        with patch.object(dialogue,"_samples",suppress):
            _,info = edit(doc)
        held_out.extend(r for r in info["speakers"] if phase((r["start"]+r["end"])/2)==offset)
    return sorted(held_out,key=lambda r:r["start"])


def run(variant,plans=False,verify=False):
    OUT.mkdir(parents=True,exist_ok=True)
    doc = load("seat",FOLDER)
    metadata = read(FOLDER/"source.json")
    filename = OUT/(variant+".mp4")
    clips,info = edit(doc)
    info["interrupted"] = interrupted(doc)
    if plans:
        write(FOLDER/(variant+"-plan.json"),info)
        return
    rows = info["timeline"]
    assert rows[-1]["end"]==metadata["duration"]
    assert all(r["agent"]!=info["blocked"] and
               abs(r["start"]-r["master_start"])<.001 and abs(r["end"]-r["master_end"])<.001 and
               abs(r["source_start"]-r["start"])<.001 and abs(r["source_end"]-r["end"])<.001 for r in rows)
    if not verify:
        if variant=="before" and filename.exists():
            raise ValueError("Baseline already archived")
        start = time.monotonic()
        raw = FOLDER/(variant+"-raw.mp4")
        engine.export_video(clips,raw,lambda *args: None)
        args = [*engine._base(),"-loglevel","error","-i",str(raw),"-map","0","-c","copy",
                "-metadata","comment="+metadata["credit"],"-movflags","+faststart",str(filename)]
        subprocess.run(args,cwd=local.ROOT,env=engine._child_env(),creationflags=engine._FLAGS,
                       check=True,timeout=60)
        info["render_s"] = round(time.monotonic()-start,2)
        print("render",info["render_s"],flush=True)
        write(OUT/(variant+".json"),info)
    else:
        archived = read(OUT/(variant+".json"))
        assert all(info[key]==archived[key] for key in ("timeline","speakers","blocked","interrupted","plan"))
    report = check(doc,filename,"main")
    write(OUT/(variant+"-check.json"),report)
    print("check",report["ok"],report["picture"]["checked_frames"],report["audio"]["max_abs_offset_ms"])
    assert report["ok"]


if __name__=="__main__":
    cv2.setNumThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--studio",action="store_true")
    parser.add_argument("--stream",action="store_true",help="Wait for verified AMI camera files during import")
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--scan",choices=list("ABCD"))
    parser.add_argument("--variant",choices=("before","after"))
    parser.add_argument("--plans",action="store_true")
    parser.add_argument("--verify",action="store_true")
    opts=parser.parse_args()
    if opts.studio:
        FOLDER = WORK/"studio"
        OUT = OUT/"studio"
    if opts.prepare:
        prepare(opts.studio)
    if opts.scan:
        scan(opts.scan,opts.stream)
    if opts.variant:
        run(opts.variant,opts.plans,opts.verify)
