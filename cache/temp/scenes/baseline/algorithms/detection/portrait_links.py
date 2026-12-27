"""Second pass over a possible short identity split inside one continuous portrait."""
from collections import Counter
from pathlib import Path
import cv2
from algorithms.video.engine import _local


def _same_patch(cap, start, before, after):
    """Verify both boundaries on adjacent frames at the *same* pixel locations."""
    t,x,y,w,h=before
    u,a,b,c,d=after
    if not 0<u-t<=.16 or min(h,d)<.17:
        return False
    area=max(0,min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
    if area<.68*(w*h+c*d-area):
        return False
    fps=cap.get(cv2.CAP_PROP_FPS)
    if fps<=0 or not cap.set(cv2.CAP_PROP_POS_MSEC,(start+t)*1000):
        return False
    previous=None
    for _ in range(round(.18*fps)+4):
        ok,frame=cap.read()
        if not ok:return False
        stamp=cap.get(cv2.CAP_PROP_POS_MSEC)/1000-start
        if previous is None and abs(stamp-t)>.025:return False
        height,width=frame.shape[:2]
        box=frame[round(max(y,b)*height):round(min(y+h,b+d)*height),
                  round(max(x,a)*width):round(min(x+w,a+c)*width)]
        if min(box.shape[:2])<32:return False
        image=cv2.cvtColor(box,cv2.COLOR_BGR2GRAY)
        if previous is not None:
            if (image.std()<7 or cv2.absdiff(image,previous).mean()>9
                    or cv2.matchTemplate(image,previous,cv2.TM_CCOEFF_NORMED)[0,0]<.78):
                return False
            if abs(stamp-u)<.002:return True
        previous=image
    return False


def _fragment(shot,seen):
    # A short isolated face B bracketed by a verified A on both sides. An
    # ambiguous or co-visible person must never disappear from the gallery.
    view=shot.get("view",{})
    if view.get("simultaneous")!=1 or view.get("cuts") or len(shot["people"])!=2:
        return
    a,b=sorted(shot["people"],key=lambda p:seen[p],reverse=True)
    if seen[a]<2 or seen[b]!=1 or len(shot["observed"].get(a,[]))<4:return
    spans=shot["support"].get(b,[])
    if len(spans)!=1:return
    start,end=spans[0]
    if end is None or end-start>1.25 or len(shot["observed"].get(b,[]))<2:return
    runs=shot["support"].get(a,[])
    if (not any(v==start for u,v in runs) or not any(u==end for u,v in runs)
            or any(u<end and (v is None or v>start) for u,v in runs)):return
    left=[r for r in shot["tracks"][a] if r[0]<start]
    right=[r for r in shot["tracks"][a] if r[0]>=end]
    pts=shot["tracks"][b]
    if not left or not right or not pts:return
    return a,b,[(left[-1],pts[0]),(pts[-1],right[0])]


def repair_portraits(doc,folder,bodies):
    seen=Counter(p for s in doc["shots"] for p in s["people"])
    paths={v["id"]:Path(folder)/v["proxy"] for v in doc["videos"]}
    retired=set()
    for shot in doc["shots"]:
        frag=_fragment(shot,seen)
        if not frag:continue
        a,b,boundaries=frag
        cap=cv2.VideoCapture(str(_local(paths[shot["video"]])),cv2.CAP_FFMPEG)
        try:
            if not cap.isOpened() or not all(_same_patch(cap,shot["start"],u,v) for u,v in boundaries):
                continue
        finally:
            cap.release()
        for key in ("observed","tracks","support"):
            items=shot[key]
            items[a]=sorted(items[a]+items.pop(b))
        shot["incomplete"].pop(b,None)
        shot["incomplete"][a]=True
        shot["people"].remove(b)
        retired.add(b)
        shot["joined_portrait"]=a
        for tr in getattr(bodies,"tracks",[]):
            if tr.shot is shot and b in tr.faces:
                tr.faces[a]+=tr.faces.pop(b)
    if retired:
        doc["people"]=[p for p in doc["people"] if p["id"] not in retired]
