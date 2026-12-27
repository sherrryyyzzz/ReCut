"""Rebuild presentation copies of a sealed panel, changing only same-seat resolution."""
import argparse
import subprocess
import shutil

import cv2
import numpy as np

from algorithms.video import engine
from scripts import dialogue_conform as match, turn_meeting as tm
from scripts import turn_compare as tc, verify_turns
from scripts.blind_lock import digest, verify, WORK
from scripts.blind_online import FOLDER, ROOT
from scripts.blind_meeting import director

HQ = FOLDER/"hq"
DEST = ROOT/"detail"


def prepare():
    HQ.mkdir(exist_ok=True)
    match.PANEL = FOLDER/"panel96-cfr.mp4"
    existing = FOLDER/"hq-select.json"
    if not existing.exists():
        tm.write(existing,match.select())
    mapping = tm.read(existing)
    config = tm.read(FOLDER/"source.json")
    assert mapping["total"] == 2400 and mapping["fps"] == 25
    seats = mapping["seats"]
    assert set(seats)==set("BCD")
    occupied = np.zeros((2400,3),bool)
    scale = "scale=570:480:flags=lanczos,pad=640:480:34:0:black,setsar=1"
    # The central image is six times the thumbnail. Match the exact inner
    # crop of the low-resolution proxy, with the same margins on the output.
    filters = ["[0:v]split=4[big][loB][loC][loD]",
               f"[big]crop=612:516:364:30,{scale},split=3[hiB][hiC][hiD]"]
    outputs = []
    for i,name in enumerate("BCD"):
        c = config["crops"][name]
        assert c==dict(x=1156,y=250+124*i,w=102,h=86)
        ranges = seats[name]["intervals"]
        for a,b in ranges:
            occupied[a:b,i] = True
        expr = "+".join(f"between(t,{(a-.25)/25:.3f},{(b-.75)/25:.3f})" for a,b in ranges) or "0"
        filters.append(f"[lo{name}]crop=102:86:1156:{c['y']},{scale}[base{name}]")
        filters.append(f"[base{name}][hi{name}]overlay=enable='{expr}':shortest=1[v{name}]")
        outputs += ["-map",f"[v{name}]","-map","0:a:0","-c:v","libx264","-threads","2",
                    "-pix_fmt","yuv420p","-preset","veryfast","-crf","13","-c:a","copy",
                    "-movflags","+faststart",str(HQ/(name+".mp4"))]
    assert (occupied.sum(axis=1)<=1).all()
    cmd = [*engine._base(),"-loglevel","error","-xerror","-threads","2",*engine._input(match.PANEL),
           "-filter_complex_threads","2","-filter_complex",";".join(filters),*outputs]
    subprocess.run(cmd,cwd=engine.ROOT,env=engine._child_env(),creationflags=engine._FLAGS,
                   timeout=360,check=True)
    def reduce(frame):
        return cv2.resize(frame,(51,43),interpolation=cv2.INTER_AREA).astype(np.float32)
    out = [match.read(HQ/(s+".mp4"),(640,480)) for s in "BCD"]
    worst = [0.,0.,0.]
    checked = 0
    for n,(im,*views) in enumerate(zip(match.read(match.PANEL,(1280,720)),*out,strict=True)):
        if occupied[n].any():
            assert match.compare(im)[0]==np.argmax(occupied[n])+1
        tiles = np.stack([reduce(im[126+124*k:212+124*k,1156:1258]) for k in range(4)])
        large = reduce(im[30:546,364:976])
        for i,frame in enumerate(views):
            shown = reduce(frame[:,34:604])
            err = np.abs(tiles-shown).mean((1,2,3))
            if np.argmin(err)!=i+1:
                raise ValueError(f"Seat mismatch at {n}: {err}")
            expected = large if occupied[n,i] else tiles[i+1]
            worst[i] = max(worst[i],float(np.abs(expected-shown).mean()))
            checked+=1
    assert checked==7200 and max(worst)<5.,worst
    assert all(match._audio(HQ/(s+".mp4"))==match._audio(match.PANEL) for s in "BCD")
    result = dict(checked=checked,enhanced=int(occupied.sum()),worst_mae=worst,
                  verified={s:digest(HQ/(s+".mp4")) for s in "BCD"},mapping=mapping)
    tm.write(HQ/"verification.json",result)
    print(checked,int(occupied.sum()),worst,flush=True)


def render():
    seal = tm.read(ROOT/"sealed.json")
    assert verify()==seal["freeze"] and all(digest(ROOT/f)==v for f,v in seal["files"].items())
    proof = tm.read(HQ/"verification.json")
    assert all(digest(HQ/(s+".mp4"))==v for s,v in proof["verified"].items())
    DEST.mkdir(exist_ok=True)
    tm.WORK = WORK
    source = seal["source"]
    source["credit"] += " / same-camera resolution conform"
    data = dict(blind=True,online="FOSDEM 2022   ·   Open Hardware Panel   ·   CC BY 2.0 BE   ·   同机位大窗回填",
                labels=tm.read(ROOT/"labels.json"))
    for phase in ("before","after"):
        doc = tm.load("seat",FOLDER)
        for v in doc["videos"]:
            if v["role"]=="alt":
                v["source"]="hq/"+v["name"]
        with director(phase):
            clips,info = tm.edit(doc)
            sealed = tm.read(ROOT/(phase+".json"))
            assert all(info[k]==sealed[k] for k in ("speakers","timeline","plan"))
            data[phase] = dict(scores=tm.read(ROOT/(phase+"-scores.json")),
                               **{k:info[k] for k in ("timeline","blocked","speakers")})
            tmp = FOLDER/(phase+"-detail-raw.mp4")
            target = DEST/(phase+".mp4")
            engine.export_video(clips,tmp,lambda *args:None)
            args = [*engine._base(),"-loglevel","error","-i",str(tmp),"-map","0","-c","copy",
                    "-metadata","comment="+source["credit"],"-movflags","+faststart",str(target)]
            subprocess.run(args,env=engine._child_env(),creationflags=engine._FLAGS,check=True)
            result = tm.check(doc,target,"main")
            assert result["ok"]
            used = 0
            for row in info["timeline"]:
                for a,b in proof["mapping"]["seats"][row["agent"]]["intervals"]:
                    used += max(0,min(b,round(row["end"]*25))-max(a,round(row["start"]*25)))
            result["same_seat_detail_source_frames"] = used
            tm.write(DEST/(phase+"-check.json"),result)
            print(phase,"enhanced source frames",used,flush=True)
    tc.render(DEST,data,source,False)
    ranges = tm.read(ROOT/"evaluation.json")["highlights"]
    tc.highlights(source["credit"],ranges,DEST)
    assert verify_turns.verify(DEST,FOLDER/"raw/A.mp4",2880,False,ranges)
    shutil.copyfile(HQ/"verification.json",DEST/"conform.json")


if __name__=="__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--render",action="store_true")
    if parser.parse_args().render:
        render()
    else:
        prepare()
