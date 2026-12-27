"""Reproduce the real meeting evaluation in isolation with portable Python.

Run from the ReCut root with runtime/python/python.exe -B scripts/check_live.py.
The labels below are held out until import, assignment and edit planning finish.
"""
from configs import local
from algorithms.video import engine
import subprocess
from backend import projects
from algorithms.detection.faces import FaceIndex
from algorithms.detection.body_models import BodyModels
from algorithms.detection.reid import BodyIndex
import argparse
import tempfile
import cv2
import json
import numpy as np
from pathlib import Path

EXAMPLE="6e027e2ea10a4d3b"
# Independently reviewed timecodes. Never passed to the detector or the planner.
BOUNDARIES=[0,7,12.4,16.4,21.4,25.6,29.8,33.4,37.4,41,44.6,48,53,57.6,61.2,65]
CLOSE=[(0,7),(29.8,33.4),(41,44.6),(53,57.6)]
WIDE=[(12.4,16.4),(44.6,48)]
HZ=25


def intervals(windows):
    mask=np.zeros(65*HZ,dtype=bool)
    for a,b in windows:
        mask[round(a*HZ):round(b*HZ)]=True
    return mask


def evaluate(doc):
    shots,plan=projects.decisions(doc)
    index={s["id"]:s for s in shots}
    main=[s for s in shots if s["role"]=="main"]
    actual=[s["start"] for s in main[1:] if s["cut"]=="hard"]
    expected=BOUNDARIES[1:-1]
    target=intervals(CLOSE+WIDE)
    avoided=intervals([(index[r["id"]]["start"],index[r["id"]]["end"]) for r in plan if r["action"]!="keep"])
    identified=intervals([(s["start"],s["end"]) for s in main if set(s["people"]) & set(doc["settings"]["blocked"])])
    known=intervals(CLOSE)
    relevant=[p for p in doc["people"] if not p.get("distant") and not p.get("fleeting")]
    def sec(values):return round(float(values.sum())/HZ,3)
    return dict(inputs=len(doc["videos"]),slots=len(main),hard_cuts=len(actual),
                matched_cuts=sum(any(abs(t-x)<.041 for x in actual) for t in expected),
                ids=len(doc["people"]),prominent=len(relevant),
                action_counts={k:sum(r["action"]==k for r in plan) for k in ("keep","replace","skip")},
                on_target_seconds=sec(target&avoided),missed_seconds=sec(target&~avoided),
                excess_seconds=sec(~target&avoided),direct_close_seconds=sec(known&identified),
                direct_close_total=sec(known),guarded_seconds=sec(intervals(
                    [(s["start"],s["end"]) for s in main if s.get("guard")])),
                review_tracks=sum(b["method"]=="review" for s in shots for b in s.get("bodies",[])),
                in_seconds=main[-1]["end"],out_seconds=round(sum(index[r["use"]]["end"]-index[r["use"]]["start"]
                    for r in plan if r["use"]),3),
                visual=projects.public(doc)["continuity"]["edited"])


def verify_frames(doc,dest):
    """Validate rendered picture against the actual source at every selected timestamp."""
    def frames(source):
        cap=cv2.VideoCapture(str(source))
        try:
            while True:
                ok,img=cap.read()
                if not ok:break
                yield cv2.resize(cv2.cvtColor(img[55:403,15:625],cv2.COLOR_BGR2GRAY),
                                 (70,40),interpolation=cv2.INTER_AREA)
        finally:cap.release()
    sources={v["id"]:list(frames(local.PROJECTS/doc["id"]/v["source"])) for v in doc["videos"]}
    shots,plan=projects.decisions(doc)
    idx={s["id"]:s for s in shots}
    choices=[]
    for r in plan:
        if not r["use"]:continue
        s=idx[r["use"]]
        choices.extend((s["video"],s["start"]+j/30) for j in range(round(30*(s["end"]-s["start"]))))
    stats=[]
    changes=0
    for i,img in enumerate(frames(dest)):
        v,t=choices[i]
        a=sources[v]
        k=min(len(a)-1,round(t*25))
        stats.append(min(float(cv2.absdiff(img,a[n]).mean()) for n in range(max(0,k-1),min(len(a),k+2))))
        changes+= v!='v1'
    assert len(stats)==len(choices)==1950 and max(stats)<12, (len(stats),max(stats))
    return {"frames":len(stats),"replaced":changes,"max_visible_region_mae":round(max(stats),3)}


def rerun(count):
    current=projects.get(EXAMPLE)
    sources=[(v["id"],v["name"],v["role"],str(local.PROJECTS/EXAMPLE/v["source"])) for v in current["videos"][:count]]
    with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as d:
        folder=Path(d)
        doc=projects.make("test","real")
        projects.ingest(doc,sources,folder,FaceIndex(folder),lambda *args:None,bodies=BodyIndex(folder,BodyModels()))
        # User choice for this fixture: restrict the person in the opening portrait.
        first=doc["shots"][0]["observed"]
        doc["settings"]["blocked"]=[max(first,key=lambda k:len(first[k]))]
        return doc


def verify_audio(doc, dest):
    """Check decoded PCM equality before encoding and sample offset after AAC mux."""
    source=local.PROJECTS/doc["id"]/doc["videos"][0]["source"]
    clips=projects.clips_for(doc,"follow")
    _,video,track=engine._assemble(clips,dest)
    count=65*48000
    assert len(track)==1 and track[0].source is not None
    def decode(src):
        cmd=[*engine._base(),"-v","error","-xerror",*engine._input(src),"-map","0:a:0","-vn",
             "-af",f"aresample=48000:async=1:first_pts=0,atrim=end_sample={count}",
             "-ar","48000","-ac","2","-f","s16le","pipe:1"]
        return subprocess.run(cmd,capture_output=True,check=True,cwd=local.ROOT,
                              env=engine._child_env(),creationflags=engine._FLAGS).stdout
    reference=decode(source)
    with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as d:
        mixed=engine._render_sound(track,Path(d),count,lambda *_:None)
        assert len(reference)==count*4 and reference==mixed.read_bytes()
    a=np.frombuffer(reference,dtype="<i2")[::2].astype(np.float32)
    b=np.frombuffer(decode(dest),dtype="<i2")[::2].astype(np.float32)
    assert len(a)==len(b)==count
    offsets=[]
    for i in range(0,65,5):
        base=i*48000+4800
        ref=a[base:base+4*48000]
        if np.std(ref)<100:continue
        match=cv2.matchTemplate(b[base-2400:base+len(ref)+2400,None],ref[:,None],cv2.TM_CCOEFF_NORMED)
        offsets.append(int(np.argmax(match))-2400)
    assert offsets and max(map(abs,offsets))<=1,offsets
    return dict(video_blocks=len(video),audio_blocks=len(track),sample_frames=count,
                windows=len(offsets),max_relative_offset_samples=max(map(abs,offsets)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--rerun",choices=[2,3],type=int,help="Analyse the first two or all three input feeds again")
    parser.add_argument("--screen",action="store_true",help="Compare the 65 second screening copy against original input images")
    args=parser.parse_args()
    cv2.setNumThreads(2)
    d=rerun(args.rerun) if args.rerun else projects.get(EXAMPLE)
    result=evaluate(d)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.screen:
        if args.rerun:parser.error("--screen requires the saved project")
        screen=local.OUT/"Recut-6e027e2ea10a4d3b-f033edc4.mp4"
        print(verify_frames(d,screen))
        print(verify_audio(d,screen))
