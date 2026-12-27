"""After scoring only. Compare an allowed source camera with the unaltered sealed cut."""
from io import BytesIO
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import cv2

from algorithms.video import engine
from scripts.independent_compare import audit_seal, SOURCE
from scripts.independent_lock import OUT, WORK, digest
from scripts.turn_meeting import read, write
from scripts import verify_turns as vt

SECTIONS = [
    (7,16,"A","01    主讲误认","A 席在说话，系统却判断为 D。13.08 秒的摇头也没拍到。"),
    (43,52,"C","02    连续短接话","47.81 秒 C 接话，48.69 秒 A 接话。成片只跟到 A。"),
    (77,86,"D","03    只发言一轮","D 席独讲 1.61 秒，画面跟到 1.50 秒。"),
    (87,96,"A","04    漏掉点头","91.48 秒 A 开始点头。成片一直留在 C 席。"),
]


def build(folder):
    marks=[]
    def text(value,x,y,size,colour="0xf1f6ff",bold=False,when=None):
        name=f"line{len(marks)}.txt"
        (folder/name).write_text(value,encoding="utf8")
        font="msyhbd" if bold else "msyh"
        spec=(f"drawtext=fontfile='C\\:/Windows/Fonts/{font}.ttc':textfile={name}:expansion=none:"
              f"fontcolor={colour}:fontsize={size}:x={x}:y={y}")
        if when:
            spec+=":enable='"+when+"'"
        marks.append(spec)
    mint="0x66e3bd"
    grey="0xb6c8df"
    gold="0xffc687"
    text("镜外  ReCut",28,20,23,mint,True)
    text("盲测复盘     /     同一时刻的原始机位与成片",222,18,25,bold=True)
    text("IS1008d    ·    保留原声    ·    避开 B 席", "w-tw-28",24,19,grey)
    text("成片    ·    两版画面相同",658,76,23,mint,True)
    text("AMI Meeting Corpus   /   CC BY 4.0    ·    评分后选取四段    ·    时间为 96 秒成片内时码",28,680,17,grey)
    text("左侧仅供核对，未参与自动选镜调整","w-tw-28",680,17,grey)
    filters=[]
    order=[]
    right=read(OUT/"after.json")["timeline"]
    inputs=[]
    for i,(start,end,seat,title,note) in enumerate(SECTIONS):
        a,b=9*i,9*(i+1)
        when=f"gte(t,{a})*lt(t,{b})"
        text("原始近景    ·    "+seat+" 席",28,76,23,gold,True,when)
        text(title,28,617,25,mint,True,when)
        text(note,309,618,23,bold=True,when=when)
        marks.append(f"drawtext=fontfile='C\\:/Windows/Fonts/consolab.ttf':text='%{{pts\\:gmtime\\:{start-a}\\:%M\\\\\\:%S}}':x=530:y=76:fontsize=25:fontcolor=0xf7dfc0:enable='{when}'")
        for shot in right:
            t=max(shot["start"],start)
            u=min(shot["end"],end)
            if u>t:
                text("画面    "+shot["agent"]+" 席","w-tw-32",76,22,bold=True,
                     when=f"gte(t,{a+t-start:.4f})*lt(t,{a+u-start:.4f})")
        inputs.extend(["-threads","2","-i",str(WORK/"meeting/raw"/(seat+".mp4"))])
        filters.extend([f"[{i+1}:v]trim=start={start}:end={end},setpts=PTS-STARTPTS,fps=30[l{i}]",
                        f"[0:v]trim=start={start}:end={end},setpts=PTS-STARTPTS[r{i}]",
                        f"[0:a]atrim=start={start}:end={end},asetpts=PTS-STARTPTS[a{i}]"])
        order.append(f"[l{i}][r{i}][a{i}]")
    filters.append("".join(order)+"concat=n=4:v=2:a=1[ll][rr][audio]")
    for label in ("l","r"):
        filters.append(f"[{label*2}]scale=586:480:flags=lanczos,setsar=1,pad=600:480:6:0:0x101827[{label}]")
    filters.append("[l][r]xstack=inputs=2:layout=0_0|624_0:fill=0x111d2f,"
                   "pad=1280:720:28:116:0x111d2f,"+",".join(marks)+"[video]")
    (folder/"filter.txt").write_text(";".join(filters),encoding="utf8")
    credit=read(WORK/"meeting/source.json")["credit"]+" / post-score diagnostic excerpts, source and output"
    args=[*engine._base(),"-loglevel","error","-xerror","-filter_complex_threads","2","-threads","2",
          "-i",str(OUT/"after.mp4"),*inputs,"-filter_complex_script","filter.txt",
          "-map","[video]","-map","[audio]","-r","30","-c:v","libx264","-threads","4","-preset","veryfast",
          "-crf","17","-pix_fmt","yuv420p",*engine._AAC,"-metadata","comment="+credit,
          "-movflags","+faststart",str(OUT/"review.mp4")]
    subprocess.run(args,cwd=folder,env=engine._child_env(),creationflags=engine._FLAGS,timeout=160,check=True)


def validate():
    path=OUT/"review.mp4"
    info,_=vt.decode(path,1080,(),{})
    assert info["ok"] and (info["width"],info["height"])==(1280,720)
    sps=vt.SAMPLE_BYTES*vt.RATE
    with patch.object(engine,"_FORMATS","wav"),vt._pcm(SOURCE) as sound:
        ref=sound.read()
    with vt._pcm(path) as sound:
        selected=b"".join(ref[a*sps:b*sps] for a,b,*_ in SECTIONS)
        audio=vt.compare_audio(BytesIO(selected),sound,36*vt.RATE)
    assert audio["ok"]
    left=right=0.
    n=0
    cap=cv2.VideoCapture(str(path))
    out=cv2.VideoCapture(str(OUT/"after.mp4"))
    for a,b,cam,*_ in SECTIONS:
        src=cv2.VideoCapture(str(WORK/"meeting/raw"/(cam+".mp4")))
        for t in range(2*a,2*b):
            cap.set(1,n*15)
            out.set(1,t*15)
            src.set(1,int(t*12.5))
            image=cap.read()[1]
            for x,source in ((28,src),(652,out)):
                got=vt.signature(image[116:596,x+6:x+592])
                exp=vt.signature(source.read()[1])
                err=float(cv2.absdiff(got,exp).mean())
                if x==28:
                    left=max(left,err)
                else:
                    right=max(right,err)
            n+=1
        src.release()
    cap.release()
    out.release()
    print("frames",info,"audio",audio["status"],"pairs",n,"max MAE",left,right)
    assert n==72 and max(left,right)<8
    write(OUT/"review-check.json",dict(video=info,audio=audio,sha256=digest(path),
          checked_pairs=n,left_max_mae=left,right_max_mae=right,source_intervals=SECTIONS))


if __name__=="__main__":
    cv2.setNumThreads(1)
    chosen=audit_seal()
    assert chosen["meeting"]=="IS1008d" and chosen["blocked"]=="B"
    assert read(OUT/"evaluation.json")["differences_s"]==0
    assert all(seat!=chosen["blocked"] for _,_,seat,*_ in SECTIONS)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        build(Path(tmp))
    validate()
