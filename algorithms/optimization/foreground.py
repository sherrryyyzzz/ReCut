"""Framing for a recurring lower-corner obstruction in fixed, wide views.

This is an extra presentation margin, never an identity signal or an
alternative to the usual checks on a candidate. Applied only in restricted edits.
"""
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from algorithms.detection.return_views import _same_view, _tiles


def _intrusion(gray, clear):
    """Dark connected foreground replacing a previously light corner."""
    h,w=gray.shape
    mask = ((gray<72) & (clear>112) & (clear-gray.astype(np.int16)>72)).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    _,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    depth=0.
    for x,y,a,b,area in stats[1:]:
        if x>.025*w or y+b<.96*h or area<.0025*h*w:
            continue
        # A nearby seated head can span almost a quarter of the width.
        # Keep the existing bottom/contact, density and recurrence tests.
        if not (.035*w<a<.24*w and .78*h<y<.925*h and area>=.25*a*b):
            continue
        depth=max(depth,1-y/h)
    return float(depth)


def _safe(shot,size):
    if shot.get("view",{}).get("cuts"):
        return False
    # Do not zoom into anyone's face or cut past a detected head.
    left=(1-size)/2
    for points in shot.get("tracks",{}).values():
        for _,x,y,w,h in points:
            if x<left+.015 or x+w>1-left-.015 or y+h>size-.045:
                return False
    return True


def _group(shots, imgs):
    # At least one multi-person composition, and a persistent change across
    # separate times. Static black borders, a single passing shadow and shots
    # containing only a close-up cannot establish the pattern.
    if len(shots)<5 or not any(s["view"].get("simultaneous",0)>=2 for s in shots):
        return
    clear=np.percentile(np.stack(imgs),80,axis=0).astype(np.uint8)
    depths=[]
    for flip in (False,True):
        def side(a):return a[:,::-1] if flip else a
        hits=[]
        for s,img in zip(shots,imgs):
            depth=_intrusion(side(img),side(clear))
            if depth:
                hits.append((s,depth))
        times=defaultdict(list)
        for s,d in hits:
            times[s["video"]].append(s["start"])
        if any(len(t)>=3 and max(t)-min(t)>6 for t in times.values()):
            depths.extend(d for _,d in hits)
    if not depths:
        return
    margin=min(.24,round(float(max(depths))+.065,2))
    # A single deeper intrusion must not disable framing on shots where
    # a slightly smaller margin keeps every detected face inside the view.
    size=round(1-margin,2)
    for s in shots:
        if _safe(s,size):
            s["foreground_margin"]=margin
        elif margin>.22 and _safe(s,.78):
            s["foreground_margin"]=.22


def suggest(doc,folder):
    groups=[]
    for s in doc["shots"]:
        s.pop("foreground_margin",None)
        if not s.get("thumb") or not s.get("view") or s["view"].get("cuts"):
            continue
        image=cv2.imdecode(np.fromfile(str(Path(folder)/s["thumb"]),dtype=np.uint8),cv2.IMREAD_COLOR)
        if image is None:continue
        descriptor=_tiles(image)
        thumb=cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),(192,144),interpolation=cv2.INTER_AREA)
        for original,shots,imgs in groups:
            if _same_view(original,descriptor):
                shots.append(s)
                imgs.append(thumb)
                break
        else:groups.append((descriptor,[s],[thumb]))
    for _,shots,imgs in groups:
        _group(shots,imgs)


def frame_choices(shots,plan):
    index={s["id"]:s for s in shots}
    for row in plan:
        shot=index.get(row["use"])
        if not shot or row.get("crop") or row["action"] not in ("keep","replace"):
            continue
        margin=shot.get("foreground_margin",0)
        if not 0<margin<=.24:
            continue
        length=shot["end"]-shot["start"]
        row["crop"]=dict(size=round(1-margin,2),points=[[0,margin/2,0],[length,margin/2,0]],
                         foreground=True)
        row["reason"]=row["reason"].rstrip("。")+"。调整构图，避开底部反复出现的前景。"
