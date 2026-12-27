"""Build a second silent sample from our own artwork, using known animated positions."""
from configs.local import SAMPLES
from scripts.make_demo import W,H,FPS,player,court,hoop,ball
import cv2 as cv
import imageio_ffmpeg as ff
import json
import math
import numpy as np

def positions(t):
    u = t/3
    return [(73+74*math.sin(u*math.pi*.85)**2,447+7*math.sin(u*math.pi*3),1.06),
            (755+130*u,268-17*math.sin(u*math.pi*2),1.7)]

def boxes(idx):
    seq=[]
    for j in range(6):
        t=j*.5
        x,y,s=positions(t)[idx]
        seq.append([t,(x-65*s)/W,(y-70*s)/H,130*s/W,129*s/H])
    return seq

def make():
    bg=court(3,495,324,544)
    hoop(bg,1115,230,1.10)
    out=ff.write_frames(str(SAMPLES/"edge.mp4"),(W,H),fps=FPS,codec="libx264",
        macro_block_size=1,pix_fmt_out="yuv420p",quality=None,
        output_params=["-crf","18","-preset","veryfast","-threads","2","-movflags","+faststart"])
    cap=cv.VideoCapture(str(SAMPLES/"main.mp4"))
    out.send(None)
    try:
        for k in range(FPS*3):
            t=k/FPS
            m=bg.copy()
            a,b=positions(t)
            player(m,*a,0,t/3)
            player(m,*b,1,t/3)
            ball(m,b[0]+305,b[1]+254+110*math.sin(t*math.pi*2)**2,54,t*2)
            out.send(np.ascontiguousarray(m))
        cap.set(cv.CAP_PROP_POS_FRAMES,9*FPS)
        for _ in range(6*FPS):
            ok,frame=cap.read()
            if not ok:raise ValueError("missing demo frame")
            out.send(cv.cvtColor(frame,cv.COLOR_BGR2RGB))
    finally:
        out.close()
        cap.release()
    labels=json.loads((SAMPLES/"labels.json").read_text(encoding="utf8"))
    labels["main"]=[
        dict(start=0,end=3,people=["p1","p2"],event="开场",tracks={"p1":boxes(0),"p2":boxes(1)}),
        dict(start=3,end=6,people=["p1"],event="出手"),
        dict(start=6,end=9,people=[],event="进球")]
    labels["people"]=labels["people"][:2]
    labels["alt"][1]["end"]=5.5
    (SAMPLES/"edge.json").write_text(json.dumps(labels,ensure_ascii=False,indent=2),encoding="utf8")

if __name__=="__main__":
    make()
