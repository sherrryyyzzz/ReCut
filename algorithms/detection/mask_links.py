"""Independent, read-only face checks for carrying a mask across camera cuts.

Match each raw detection track directly to the requested owner's observations
or to the exact frame selected by the user. Neither a proposed match nor a
shared seat/position supplies another identity reference.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import math
from pathlib import Path
import re
import stat
import threading

import cv2
import numpy as np

from .audit_models import _FaceModel, _thumbnail
from .faces import _unit
from .mask_retrack import _reduce, _seek


# The OpenCV networks are stateful. Each bounded worker owns one network.
# Serialize planning passes so concurrent UI requests share the same results.
_gate = threading.Lock()
_workers = ThreadPoolExecutor(max_workers=3, thread_name_prefix="mask-face")
_net = threading.local()
_ERRORS = (cv2.error, OSError, RuntimeError, ValueError, AttributeError)
_MAX_TRACKS = 256
_MAX_PORTRAITS = 128
_MAX_SAMPLES = 96
_MAX_SOURCES = 12


def _local(folder, name, pattern):
    if not isinstance(name, str) or not re.fullmatch(pattern, name):
        return
    path = folder / name
    try:
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size <= 0
                or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or path.resolve(strict=True) != path):
            return
        return path, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
    except _ERRORS:
        return


def _model():
    if not hasattr(_net, "model"):
        try:
            _net.model = _FaceModel()
        except _ERRORS:
            _net.model = None
    return _net.model


@lru_cache(maxsize=512)
def _portrait(file):
    try:
        path = file[0]
        image = _thumbnail(path.parent.parent, "faces/" + path.name)
        if image is not None:
            return _model().reference(image)
    except _ERRORS:
        return None


@lru_cache(maxsize=16)
def _frame(file, at):
    """Use the displayed frame, also for a seed between proxy timestamps."""
    cap = None
    try:
        cap = cv2.VideoCapture(str(file[0]), cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_N_THREADS, 2, cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 1500,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1500])
        fps = cap.get(cv2.CAP_PROP_FPS)
        if (cap.isOpened() and 0 < fps <= 240
                and 0 < cap.get(cv2.CAP_PROP_FRAME_WIDTH)*cap.get(cv2.CAP_PROP_FRAME_HEIGHT) <= 4096**2):
            (stamp, image), _ = _seek(cap, at, fps)
            if 0 <= at-stamp <= max(.08, 1.8/fps):
                return stamp, _reduce(image)
    except _ERRORS:
        return None
    finally:
        if cap is not None:
            cap.release()


def _extract(image, box, manual):
    h,w = image.shape[:2]
    x,y,a,b = np.asarray(box)*(w,h,w,h)
    if min(a,b) < 28:
        return
    if manual:
        # Detect the whole frame to avoid picking a background face in a
        # tight crop. Reject a box enclosing two people or just part of one.
        part, left, top = image, 0, 0
        width, height = w, h
    else:
        # The stored observations are proposals only. Redetect and align on
        # a small patch of the real frame, preserving its native aspect ratio.
        side = round(min(w,h,max(a,b)*1.8))
        left = max(0,min(w-side,round(x+(a-side)/2)))
        top = max(0,min(h-side,round(y+(b-side)/2)))
        part = cv2.resize(image[top:top+side,left:left+side], (160,160),
                          interpolation=cv2.INTER_AREA if side>160 else cv2.INTER_LINEAR)
        width = height = side
    choices = []
    for (u,v,m,n), vector in _model().detect(part):
        u,v,m,n = left+u*width,top+v*height,m*width,n*height
        area = max(0,min(x+a,u+m)-max(x,u))*max(0,min(y+b,v+n)-max(y,v))
        if manual:
            if not (x <= u+m/2 <= x+a and y <= v+n/2 <= y+b and area >= .55*m*n):
                continue
            if min(m,n)<28 or m*n < .045*a*b:
                return
        elif area < .46*(a*b+m*n-area):
            continue
        choices.append(vector)
    if len(choices) == 1 and np.isfinite(choices[0]).all():
        return choices[0]


@lru_cache(maxsize=4096)
def _sample(file, start, t, box, manual):
    """Cache failed alignments too. Replaced proxies have a new file key."""
    try:
        current = _frame(file, round(start+t, 6))
        if current is not None and current[0] >= start-.000001:
            vector = _extract(current[1], box, manual)
            if vector is not None:
                return current[0], vector
    except _ERRORS:
        return None


def _valid(length, t, box):
    return (isinstance(box, (tuple,list)) and len(box)==4
            and all(type(i) in (int,float) and abs(i)<=1e9 and math.isfinite(i) for i in (t,*box))
            and 0 <= t < length and min(box[:2])>=0 and min(box[2:])>0
            and box[0]+box[2] <= 1.000001 and box[1]+box[3] <= 1.000001)


def _tracks(shot):
    if shot.get("view",{}).get("cuts"):
        return {}
    entries = {}
    length = shot["end"]-shot["start"]
    for pid,times in shot.get("observed",{}).items():
        if len(times)<3:
            continue
        direct = set(times)
        rows = [r for r in shot.get("tracks",{}).get(pid,())
                if len(r)==5 and r[0] in direct and _valid(length,r[0],r[1:])]
        if len(rows)<3 or rows[-1][0]-rows[0][0]<.16:
            continue
        middle = rows[len(rows)//2]
        if middle[4] >= .065:
            entries[pid] = rows
    return entries


def _conflicts(shots, owners):
    """Two distinct observations in one frame veto a link project-wide."""
    result = defaultdict(set)
    for shot in shots:
        observations = shot.get("observed",{})
        for owner in owners.intersection(observations):
            times = set(observations[owner])
            for pid,other in observations.items():
                if pid != owner and _together(shot,owner,pid,times,other):
                    result[owner].add(pid)
    return result


def _together(shot,a,b,times,other):
    if not times.isdisjoint(other):
        return True
    support = shot.get("support",{})
    return any((end is None or end>v) and (stop is None or stop>t)
               for t,end in support.get(a,()) for v,stop in support.get(b,()))


def _later(doc, shots, origin):
    """A replacement camera occupies the main slot to which it is assigned."""
    order = {s["id"]:i for i,s in enumerate(doc["shots"])}
    manual = {alt:main for main,alt in doc.get("settings",{}).get("overrides",{}).items()}

    def slot(s):
        sid = s["id"]
        return order.get(manual.get(sid,s.get("paired")),order[sid])

    return [s for s in shots if slot(s)>slot(origin)]


def _seed_identity(shot,at,box):
    """Use an overlapping raw face only to veto known co-visible people."""
    x,y,w,h = box
    near = set()
    for pid,times in shot.get("observed",{}).items():
        stamps = {t for t in times if abs(t-at)<.12}
        for t,u,v,a,b in shot.get("tracks",{}).get(pid,()):
            if t in stamps and x<=u+a/2<=x+w and y<=v+b/2<=y+h:
                near.add(pid)
    return near if len(near)==1 else set()


def _quality(rows):
    return rows[len(rows)//2][4] * min(len(rows), 12)


def _evidence(file, start, rows, source=False):
    # Sample separated *direct* detections, never flow or body-only rows.
    # The third view helps establish a reference despite a short head turn.
    def read(q):
        t,*box = rows[round(q*(len(rows)-1))]
        return _sample(file, start, t, tuple(box), False)

    samples = {}
    for sample in _workers.map(read, (.18,.82,.50) if source else (.18,.82)):
        if sample is not None:
            samples[sample[0]] = sample[1]
    if not source and len(samples)<2:
        sample = _workers.submit(read,.5).result()
        if sample is not None:
            samples[sample[0]] = sample[1]
    if len(samples)<2 or max(samples)-min(samples)<.12:
        return
    matrix = np.stack(list(samples.values()))
    if np.min(matrix@matrix.T) >= .40:
        return matrix


def _score(reference, target):
    """Cosine of the two means, supported by distinct frames on both sides."""
    pairs = reference@target.T
    if pairs.max(0).min() < .49:
        return 0.
    if len(reference)==1:
        if pairs.min() < .54:
            return 0.
    elif np.count_nonzero(pairs.max(1)>=.49)<2:
        return 0.
    return min(1.,float(_unit(reference.mean(0))@_unit(target.mean(0))))


def _choose(shot, proposals):
    """Ambiguous independent identities abstain in both directions."""
    result = {}
    for owner,candidates in proposals.items():
        candidates.sort(reverse=True,key=lambda item:item[0])
        score,target,source,vec = candidates[0]
        if score < .58:
            continue
        ambiguous = False
        for other,raw,_,adjacent in candidates[1:]:
            if score-other >= .09 and other < .58:
                break
            # A continuous one-face portrait may have split IDs. Two
            # independent faces, even similar ones, cannot be conflated.
            if (shot.get("view",{}).get("simultaneous")!=1
                    or _together(shot,target,raw,set(shot["observed"][target]),shot["observed"][raw])
                    or float(vec@adjacent) < .55):
                ambiguous = True
                break
        if ambiguous:
            continue
        if any(value>=min(.58,score-.09) and pid==target for who,choices in proposals.items()
               if who!=owner for value,pid,_,_ in choices):
            continue
        result[owner] = dict(target=target, score=round(score,4), source=source)
    return result


def match(doc, folder: Path, owners: list[str], *, seed=None) -> dict:
    """Return reviewable links by shot and mask owner, without changing doc."""
    if not owners or (seed is not None and (len(owners)!=1 or not isinstance(seed,dict))):
        return {}
    folder = Path(folder).absolute()
    files = {v["id"]:_local(folder,v.get("proxy"),r"proxy/[A-Za-z0-9_-]+\.mp4")
             for v in doc.get("videos",())}
    shots = [s for s in doc.get("shots",()) if files.get(s.get("video"))]
    if len(shots)<2:
        return {}
    with _gate:
        return _match(doc, folder, files, shots, set(owners), seed)


def _match(doc, folder, files, shots, owners, seed):
    tracks = {s["id"]:_tracks(s) for s in shots}
    if not any(tracks.values()):
        return {}
    refs = defaultdict(list)
    if seed is not None:
        shot = next((s for s in shots if s["id"]==seed.get("id")), None)
        if shot is None:
            return {}
        shots = _later(doc,shots,shot)
        at, box = seed.get("at"), seed.get("box")
        if not shots or not _valid(shot["end"]-shot["start"],at,box):
            return {}
        sample = _workers.submit(_sample,files[shot["video"]],shot["start"],at,tuple(box),True).result()
        if sample is None:
            return {}
        owner = next(iter(owners))
        refs[owner].append((shot["id"],np.stack([sample[1]])))
        conflicts = defaultdict(set)
        for pid,others in _conflicts(doc["shots"],_seed_identity(shot,at,box)).items():
            conflicts[owner].update(others)
    else:
        conflicts = _conflicts(doc["shots"],owners)
        attempted = 0
        for owner in sorted(owners):
            sources = [s for s in shots if owner in tracks[s["id"]]]
            sources.sort(key=lambda s:-_quality(tracks[s["id"]][owner]))
            for s in sources[:3]:
                if attempted >= _MAX_SOURCES:
                    return {}  # Do not silently ignore a possible rival owner.
                attempted += 1
                data = _evidence(files[s["video"]],s["start"],tracks[s["id"]][owner],True)
                if data is None:
                    continue
                if refs[owner] and _score(refs[owner][0][1],data)<.48:
                    continue
                refs[owner].append((s["id"],data))
                if len(refs[owner])==2:
                    break
    if not refs:
        return {}
    names = {p["id"]:p.get("thumb") for p in doc.get("people",())}
    portraits, result = {}, {}
    examined = reads = 0
    candidates = sorted(shots,key=lambda s:(s.get("role")=="alt",
                         not bool(owners.intersection(s.get("return_risks",())))))
    for shot in candidates:
        sid = shot["id"]
        missing = refs.keys() - set(shot.get("people",())) - set(shot.get("observed",{}))
        if not missing or not tracks[sid]:
            continue
        if (examined+len(tracks[sid])>_MAX_TRACKS or reads>=_MAX_SAMPLES):
            break
        examined += len(tracks[sid])
        proposals = defaultdict(list)
        eligible = {p:[who for who in missing if p not in conflicts[who]]
                    for p in tracks[sid] if p not in owners}
        unseen = [pid for pid,who in eligible.items() if who and pid not in portraits]
        if len(portraits)+len(unseen)>_MAX_PORTRAITS:
            break
        for pid,vector in zip(unseen,_workers.map(lambda p:_shortlist(folder,names.get(p)),unseen)):
            portraits[pid] = vector
        for pid,possible in eligible.items():
            if not possible:
                continue
            quick = portraits[pid]
            if quick is not None:
                possible = [owner for owner in possible
                            if any((v@quick).max()>=.36 for _,v in refs[owner])]
            if not possible:
                continue
            if reads+3>_MAX_SAMPLES:
                return result  # Never choose from a partially evaluated shot.
            reads += 3
            target = _evidence(files[shot["video"]],shot["start"],tracks[sid][pid])
            if target is None:
                continue
            for owner in possible:
                score,source = max(((_score(ref,target),sid0) for sid0,ref in refs[owner]),
                                   key=lambda pair:pair[0])
                if score >= .49:
                    proposals[owner].append((score,pid,source,_unit(target.mean(0))))
        chosen = _choose(shot,proposals)
        if chosen:
            result[sid] = chosen
    return result


def _shortlist(folder, name):
    file = _local(folder,name,r"faces/[A-Za-z0-9_-]+\.(?:jpg|jpeg|png)")
    return _portrait(file) if file else None
