"""Score-independent assembly of selected passages from the two comparison films."""
import argparse
from io import BytesIO
import subprocess
from unittest.mock import patch

import cv2

from algorithms.video import engine
from scripts import verify_turns as vt
from scripts.turn_meeting import read, write
from scripts.voice_lock import OUT, WORK, verify, digest
from scripts.voice_trial import DEV

ROOT=OUT.parent


def clip_frames(path, starts, review=False):
    capture=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    try:
        assert capture.isOpened() and capture.get(5)==30
        assert (capture.get(3),capture.get(4))==(1280,720)
        assert capture.get(7)==(1800 if review else 2880)
        for t in starts:
            if t>0 and not review:
                assert capture.set(cv2.CAP_PROP_POS_FRAMES,t*30)
            for _ in range(180):
                ok,img=capture.read()
                assert ok
                yield vt.signature(img)
    finally:
        capture.release()


def run(starts, check):
    cv2.setNumThreads(1)
    assert len(starts)==5 and min(starts)>=0 and max(starts)<=90
    assert all(b-a>=6 for a,b in zip(starts,starts[1:]))
    source=[ROOT/"development",OUT]
    paths=[f/"comparison.mp4" for f in source]
    clips=[[5,11,45,80,89],starts]
    reference=bytearray()
    for f,path,group,wav in zip(source,paths,clips,[DEV/"source/mix.wav",WORK/"source/mix.wav"]):
        sealed=read(f/"sealed.json")
        assert verify()==sealed["freeze"]
        validation=read(f/"validation.json")
        assert validation["ok"] and digest(path)==validation["comparison"]["sha256"]
        with patch.object(engine,"_FORMATS","wav"),vt._pcm(wav) as fp:
            data=fp.read()
        sps=vt.RATE*vt.SAMPLE_BYTES
        for t in group:
            reference.extend(data[t*sps:(t+6)*sps])
    target=ROOT/"review.mp4"
    if not check:
        args=[*engine._base(),"-loglevel","error","-xerror","-filter_complex_threads","2"]
        filters,labels=[],[]
        for i,(path,group) in enumerate(zip(paths,clips)):
            args.extend(["-threads","2","-i",str(path)])
            for j,t in enumerate(group):
                tag=str(i)+str(j)
                filters.append(f"[{i}:v]trim=start_frame={t*30}:end_frame={(t+6)*30},setpts=PTS-STARTPTS[v{tag}]")
                filters.append(f"[{i}:a]atrim=start={t}:end={t+6},asetpts=PTS-STARTPTS[a{tag}]")
                labels.append(f"[v{tag}][a{tag}]")
        filters.append("".join(labels)+"concat=n=10:v=1:a=1[v][a]")
        ids=" / ".join(read(p/"labels.json")["meeting"] for p in source)
        args.extend(["-filter_complex",";".join(filters),"-map","[v]","-map","[a]","-r","30",
                  "-c:v","libx264","-threads","3","-preset","veryfast","-crf","17","-pix_fmt","yuv420p",
                  *engine._AAC,"-metadata","comment=AMI Meeting Corpus / "+ids+
                  " / https://groups.inf.ed.ac.uk/ami/corpus/ / CC BY 4.0 / review excerpts selected after grading",
                  "-movflags","+faststart",str(target)])
        subprocess.run(args,check=True,timeout=300,creationflags=engine._FLAGS)
    actual=clip_frames(target,range(10),True)
    errors=[]
    for path,group in zip(paths,clips):
        for f in clip_frames(path,group):
            errors.append(float(cv2.absdiff(next(actual),f).mean()))
    assert len(errors)==1800 and max(errors)<6 and next(actual,None) is None
    with vt._pcm(target) as fp:
        sound=vt.compare_audio(BytesIO(reference),fp,60*vt.RATE)
    assert sound["ok"]
    report=dict(ok=True,start_seconds=clips,segment_length=6,checked=len(errors),
                worst_mae=max(errors),audio=sound,sha256=digest(target))
    write(ROOT/"review-check.json",report)
    print("Review checked",len(errors),max(errors),sound["max_abs_offset_ms"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--blind",nargs=5,required=True,type=int)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    run(args.blind,args.check)
