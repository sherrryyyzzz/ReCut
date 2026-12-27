"""Check repeated camera angles against the project's local portraits.

A background match alone cannot establish identity. A separate face comparison
or evidence of an occupied position can veto a shot without relabelling it.
"""
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def _tiles(image):
    """Summarize fixed, textured regions. Blank walls are not camera evidence."""
    gray = cv2.cvtColor(cv2.resize(image, (128, 96), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)
    data = gray.reshape(6,16,8,16).transpose(0,2,1,3).reshape(48,256).astype(np.float32)
    mean = data.mean(axis=1,keepdims=True)
    center = data-mean
    norm = np.linalg.norm(center,axis=1,keepdims=True)
    return mean[:,0], center/np.maximum(norm,1.), norm[:,0] > 150.


def _same_view(a, b):
    ma, x, tx = a
    mb, y, ty = b
    votes = (tx & ty & (np.abs(ma-mb)<18.) &
             (np.einsum("ij,ij->i",x,y)>.84)).reshape(6,8)
    # Require support across the frame, not just one stationary object.
    return (votes.sum() >= 9 and votes.any(axis=0).sum() >= 4 and
            votes.any(axis=1).sum() >= 3)


def _anchors(shot):
    if shot.get("view",{}).get("cuts"):
        return {}
    trusted = {}
    for key, times in shot.get("observed",{}).items():
        if len(times)<3 or times[-1]-times[0] < .32:
            continue
        observed = set(times)
        pts = np.asarray([r[1:] for r in shot["tracks"][key] if r[0] in observed])
        if len(pts)<3:
            continue
        centers = pts[:,:2]+.5*pts[:,2:]
        x,y = np.median(centers,axis=0)
        h = float(np.median(pts[:,3]))
        if h >= .095 and np.percentile(abs(centers[:,0]-x),90) <= max(.07,.48*h):
            trusted[key] = (float(x),float(y),h)
    return trusted


def _near(a,b):
    x,y,h = a
    u,v,d = b
    return (abs(x-u)<max(.065,.52*min(h,d)) and abs(y-v)<max(.11,.75*min(h,d))
            and min(h,d)>.62*max(h,d))


def _occupied(shot, point):
    """Require evidence of an occupant, including a person looking down."""
    x,y,h = point
    for box in shot.get("bodies",()):
        if box.get("samples",0) < 2:
            continue
        rows = box["path"]["points"]
        hits = sum(u-.025 <= x <= u+w+.025 and v-.18*b <= y <= v+.68*b
                   for _,u,v,w,b in rows)
        if hits >= max(2,.35*len(rows)):
            return True
    for rows in shot.get("tracks",{}).values():
        if sum(_near(point,(u+w/2,v+b/2,b)) for _,u,v,w,b in rows)>=2:
            return True
    return False


def _references(doc, folder):
    """A fresh alignment of the best retained portraits, never stored features."""
    from .audit_models import _thumbnail, _FaceModel
    refs = {}
    relevant = {key for s in doc["shots"] for key,t in s.get("observed",{}).items()
                if len(t)>=5}
    if not relevant:
        return refs
    model = _FaceModel()
    for person in doc["people"]:
        pid = person["id"]
        if pid not in relevant or not person.get("thumb"):
            continue
        image = _thumbnail(Path(folder).resolve(),person["thumb"])
        if image is not None:
            vector = model.reference(image)
            if vector is not None:
                refs[pid] = vector
    return refs


def flag_return_views(doc, folder):
    # Bound time and memory on long recordings. Evidence from current raw
    # detections only, never chain one inferred risk into the next shot.
    for shot in doc["shots"]:
        shot.pop("return_risks",None)
        shot.pop("portrait_matches",None)
    refs = _references(doc, folder)
    # Evaluate returns across a main edit and its full-length original feeds.
    shots = sorted(doc["shots"],key=lambda s:s["start"])
    views = {}
    anchors = [_anchors(s) for s in shots]
    def view(i):
        if i not in views:
            path = Path(folder)/shots[i]["thumb"]
            image = cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_COLOR)
            views[i] = None if image is None else _tiles(image)
        return views[i]
    for i,shot in enumerate(shots):
        views.pop(i-97,None)
        if (shot.get("view",{}).get("cuts") or not shot.get("thumb") or
                not (shot.get("bodies") or shot.get("tracks")) or view(i) is None):
            continue
        seen = set(shot["people"])
        support = defaultdict(list)
        for j in range(max(0,i-96),min(len(shots),i+97)):
            if (i==j or abs(shot["start"]-shots[j]["start"])>90 or
                    not shots[j].get("thumb") or not anchors[j].keys()-seen or
                    view(j) is None or not _same_view(view(i),view(j))):
                continue
            for pid, place in anchors[j].items():
                if pid not in seen:
                    support[pid].append((j,place))
                    if pid not in refs:
                        continue
                    for key, observed in anchors[i].items():
                        if (key not in refs or not _near(place,observed)
                                or len(shots[j]["observed"][pid]) < 5
                                or len(shot["observed"][key]) < 5):
                            continue
                        score = float(refs[pid] @ refs[key])
                        if score >= .52:
                            history = shot.setdefault("portrait_matches",{})
                            history[pid] = max(round(score,3),history.get(pid,0.))
        for pid, windows in support.items():
            # Either separate sightings, or one sustained direct track
            # covering a second or more. The seat must still be occupied.
            for k,(j,place) in enumerate(windows):
                times = shots[j]["observed"][pid]
                sustained = len(times)>=8 and times[-1]-times[0] >= 1.
                repeated = any(shots[j]["video"]==shots[l]["video"] and
                               abs(shots[j]["start"]-shots[l]["start"])>=2.0 and _near(place,other)
                               for l,other in windows[:k])
                if (sustained or repeated) and _occupied(shot,place):
                    shot.setdefault("return_risks",[]).append(pid)
                    break
    focus_gallery(doc)


def focus_gallery(doc):
    """Prioritize clear main portraits. Keep every fragment available in the UI."""
    if len(doc["people"])<=16:
        return
    slots=[]
    score=defaultdict(float)
    for s in doc["shots"]:
        if s["role"]!="main":
            continue
        candidates=set()
        for pid, times in s.get("observed",{}).items():
            if len(times)<5 or times[-1]-times[0]<.8:
                continue
            sizes=[p[4] for p in s.get("tracks",{}).get(pid,())]
            if not sizes:
                continue
            h=float(np.median(sizes))
            score[pid]+=h*min(4,times[-1]-times[0])
            if h>=.175:
                candidates.add(pid)
        if candidates:
            if s.get("view",{}).get("simultaneous")==1:
                candidates={max(sorted(candidates),key=lambda k:len(s["observed"][k]))}
            slots.append((candidates,set(s.get("portrait_matches",()))|set(s.get("return_risks",()))))
    important=set()
    for candidates, risks in sorted(slots,key=lambda t:-max(score[p] for p in t[0])):
        if len(candidates)==1 and important.intersection(risks):
            continue
        important.update(candidates)
    if len(important)<2:
        return
    for person in doc["people"]:
        person["secondary"]=person["id"] not in important
    doc["focused_gallery"]=True
