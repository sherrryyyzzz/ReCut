"""Recover a local mask from fragmented observations in a single camera.

Only applies to the current main shot. Hints are reviewable geometry, never
new identity references, assignments or permission to use another camera.
"""
from collections import defaultdict
from functools import lru_cache
from bisect import bisect_left

import cv2
import numpy as np

from algorithms.detection import mask_links
from algorithms.detection.mask_retrack import _reduce


def _centers(row):
    t,x,y,w,h = row
    return x+w/2, y+h/2


def _direct(raw, pid):
    seen = set(raw.get('observed', {}).get(pid, ()))
    return [r for r in raw.get('tracks', {}).get(pid, ()) if r[0] in seen]


def _sample_rows(rows, count=4):
    return [rows[j] for j in np.linspace(0,len(rows)-1,min(count,len(rows)),dtype=int)]


@lru_cache(maxsize=512)
def _shirt(file, start, row):
    """Quantized hue support below and either side of a local face."""
    frame = mask_links._frame(file, round(start+row[0],6))
    if frame is None or frame[0] < start-.000001:
        return
    image = frame[1]
    height, width = image.shape[:2]
    _,x,y,w,h = row
    values = []
    for delta in (0,-1,1):
        cx = x + (.5+delta)*w
        patch = image[round((y+h)*height):round((y+1.98*h)*height),
                      max(0,round((cx-.56*w)*width)):max(0,round((cx+.56*w)*width))]
        votes = np.zeros(180)
        if patch.size:
            tone,sat,val = cv2.split(cv2.cvtColor(patch,cv2.COLOR_BGR2HSV))
            good = (sat>=57) & (val>=65) & (val<=242)
            counts = np.bincount(tone[good],minlength=180)/tone.size
            votes = sum(np.roll(counts,j) for j in range(-9,10))
        values.append(votes)
    return np.array(values)


def _signature(raw, pid, files, manual):
    # Require the same strong garment hue under a sustained, clear face in
    # independent shots. Ignore skin tones and low-saturation clothing.
    references = []
    for s in raw.values():
        if s['role']!='main' or s['id'] in manual or s.get('distant_group') or s.get('view',{}).get('cuts'):
            continue
        file = files.get(s.get('video'))
        rows = _direct(s,pid)
        if not file or len(rows)<6 or rows[-1][0]-rows[0][0]<1 or rows[len(rows)//2][4]<.115:
            continue
        readings = [_shirt(file,s['start'],tuple(r)) for r in _sample_rows(rows,3)]
        if all(r is not None for r in readings):
            references.append(np.median(readings,axis=(0,1)))
        if len(references)>=4:
            break
    if len(references)>=2:
        support = np.sort(references,axis=0)[-2]
        tone = int(np.argmax(support))
        if 30<=tone<=163 and support[tone]>.36:
            return tone


def _distinct_track(views, shot, pid, files, peers):
    """Require a repeated face ID AND unique color support in both views."""
    if len(peers)<2:
        return
    tone = _signature(views.raw,pid,files,views.manual)
    if tone is None:
        return
    votes = defaultdict(list)
    for s in peers:
        raw = views.raw[s['id']]
        file = files.get(raw.get('video'))
        if not file or len(raw.get('observed',{}))>16:
            return
        matches = []
        for key in raw.get('observed',{}):
            rows = _direct(raw,key)
            if len(rows)<3 or rows[-1][0]-rows[0][0]<.28:
                continue
            scores = []
            for r in _sample_rows(rows):
                support = _shirt(file,raw['start'],tuple(r))
                if support is not None:
                    # A shoulder can belong to the person in the next seat.
                    scores.append(max(support[0,tone], .48*support[1:,tone].max()))
            if len(scores)>=3 and np.median(scores) >= .26:
                matches.append((key,max(scores)))
        if len(matches)>1:
            return
        for key,score in matches:
            votes[key].append((s['id'],score))
    if len(votes)==1:
        key,entries = next(iter(votes.items()))
        if len(entries)>=2 and shot['id'] in dict(entries) and max(dict(entries).values())>.32:
            return key


def _group(raw, shot, pid, views, files, base):
    # A tentative body can carry the ID of the face above it. Verify that
    # face is actually present here, including on a return to the same view.
    peers = [shot]
    for s in views.groups:
        if s is shot or abs(s['start']-shot['start'])>90:
            continue
        if views.same(shot,s):
            peers.append(s)
        if len(peers)>=4:
            break
    anchors = set()
    for s in peers:
        for body in s.get('bodies',()):
            if (pid in s.get('hold_ids',{}).get(body['owner'],()) and body.get('anchor')
                    and not body.get('manual') and len(body['path']['points'])>=5
                    and len(_direct(views.raw[s['id']],body['anchor']))>=4):
                anchors.add(body['anchor'])
    if len(anchors)==1:
        key = next(iter(anchors))
        if len(_direct(raw,key))>=4:
            return key
    if not base and not anchors and not shot.get('hold_ids') and shot in views.groups:
        return _distinct_track(views,shot,pid,files,peers)


def _separate(raw, key, base):
    """Trim only the headroom above a foreground face near a second row."""
    if len(base)!=1:
        return
    path = base[0]
    if any(r[3:]==[1.,1.] for r in path):
        return
    direct = _direct(raw,key)
    if not direct:
        if len(path)!=1:
            return
        _,x,y,w,h = path[0]
        # A stationary held body can include the seat behind it. Keep the
        # entire width and bottom, and headroom above the lower observation.
        lower = [r for rows in raw.get('tracks',{}).values() for r in rows
                 if x<=_centers(r)[0]<=x+w and y+.33*h<=_centers(r)[1]<=y+.75*h]
        if not lower:
            return
        ceiling = min(y+.24*h,min(r[2]-.18*r[4] for r in lower))
    else:
        if len(direct)<5 or np.ptp([r[2] for r in direct])>.065:
            return
        x,y,w,h = np.median(direct,axis=0)[1:]
        ceiling = min(r[2]-.16*r[4] for r in raw['tracks'][key])
    if not any(len([r for r in _direct(raw,other)
                    if x-.4*w<_centers(r)[0]<x+1.4*w
                    and y-.85*h<_centers(r)[1]<ceiling])>=3
               for other in raw.get('observed',{}) if other!=key):
        return
    if any(ceiling>=v+.4*b for _,u,v,a,b in path):
        return
    from .mosaic import _key
    return [[_key(t,u,max(v,ceiling),u+a,v+b) for t,u,v,a,b in path]]


def _displace(prev, gray, center, size):
    # Track translation, not accumulated scale. A face turning sideways
    # can shrink to a narrow strip and still needs the whole head covered.
    lower = np.maximum(0,np.rint(center-size*.65).astype(int))
    upper = np.rint(center+size*.65).astype(int)
    roi = prev[lower[1]:upper[1],lower[0]:upper[0]]
    if min(roi.shape)<8:
        return
    points = cv2.goodFeaturesToTrack(roi,50,.01,3,blockSize=3)
    if points is None or len(points)<4:
        return
    xy = points.reshape(-1,2) + lower.astype(np.float32)
    opt = dict(winSize=(17,17),maxLevel=2)
    new,ok,err = cv2.calcOpticalFlowPyrLK(prev,gray,xy,None,**opt)
    if new is None:
        return
    back,rev,_ = cv2.calcOpticalFlowPyrLK(gray,prev,new,None,**opt)
    if back is None:
        return
    good = ((ok.ravel()>0) & (rev.ravel()>0) & (err.ravel()<30) &
            (np.linalg.norm(back-xy,axis=1)<1.8))
    if good.sum()<max(4,len(points)*.33):
        return
    step = np.median((new-xy)[good],axis=0)
    if max(abs(step)/size)<.63:
        return step


@lru_cache(maxsize=96)
def _trace(file,start,end,observations):
    """Project real observations in both directions, without crossing cuts."""
    reader = cv2.VideoCapture(str(file[0]),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
    times, images = [], []
    try:
        if (not reader.isOpened() or not 10<=reader.get(cv2.CAP_PROP_FPS)<=60
                or not 0<reader.get(3)*reader.get(4)<=4096**2):
            return
        reader.set(cv2.CAP_PROP_POS_MSEC,max(0,start-.25)*1000)
        for _ in range(560):
            ok,frame = reader.read()
            if not ok:
                break
            t = round(reader.get(cv2.CAP_PROP_POS_MSEC)/1000-start,6)
            if t>=end-start-.000001:
                break
            if t<0:
                continue
            if len(images)>=250 or (times and not 0<t-times[-1]<=.12):
                return
            gray = cv2.cvtColor(_reduce(frame),cv2.COLOR_BGR2GRAY)
            if images and gray.shape != images[0].shape:
                return
            images.append(gray)
            times.append(t)
    finally:
        reader.release()
    if not times or times[0]>.06 or end-start-times[-1]>.12:
        return
    scale = np.array(images[0].shape[::-1])
    anchors = {}
    for r in observations:
        i = min(bisect_left(times,r[0]),len(times)-1)
        if i and abs(times[i-1]-r[0])<abs(times[i]-r[0]):
            i -= 1
        anchors[i] = np.array(_centers(r))*scale,np.array(r[3:])*scale
    def walk(order, step):
        seed = None
        for i in order:
            if i in anchors:
                center,size = anchors[i]
                seed = i
            elif seed is not None:
                delta = _displace(images[i-step],images[i],center,size)
                if delta is None or abs(times[i]-times[seed])>5:
                    seed = None
                    continue
                center = center+delta
                if (center<0).any() or (center>scale).any():
                    seed = None
                    continue
            if seed is not None:
                yield i,(center,size,abs(times[i]-times[seed]))
    forward = dict(walk(range(len(times)),1))
    backward = dict(walk(range(len(times)-1,-1,-1),-1))
    result = []
    for i,t in enumerate(times):
        options = [d[i] for d in (forward,backward) if i in d]
        if not options:
            return
        center,size,age = min(options,key=lambda x:x[2])
        if len(options)==2 and age>.08:
            a,b = options
            if max(abs(a[0]-b[0])/np.maximum(a[1],b[1]))>1.35:
                return
            center = (a[0]*b[2]+b[0]*a[2])/(a[2]+b[2])
        result.append((t,*(center/scale),*(size/scale),age))
    return result


def _fragment(raw, shot, target, pid):
    """Choose observations on one continuous body through a change of ID."""
    current = _direct(raw,target)
    if not current:
        return []
    anchors = []
    for b in shot.get('bodies',()):
        if b.get('manual'):
            continue
        rows = b['path']['points']
        if (not rows or rows[0][0]>.2 or rows[-1][0]<shot['end']-shot['start']-.25
                or any(v[0]-u[0]>.36 for u,v in zip(rows,rows[1:]))):
            continue
        def belongs(r):
            t,x,y,w,h = min(rows,key=lambda v:abs(v[0]-r[0]))
            u,v = _centers(r)
            return abs(t-r[0])<.22 and x<=u<=x+w and y-.12*h<=v<=y+.58*h
        if not all(belongs(r) for r in current):
            continue
        accepted = []
        for key in raw.get('observed',{}):
            if key not in (target,pid,b['owner'],b.get('anchor')) and pid not in shot.get('hold_ids',{}).get(key,()):
                continue
            accepted.extend(r for r in _direct(raw,key) if belongs(r))
        if (len(accepted)>len(current) and len({r[0] for r in accepted})==len(accepted)
                and min(r[0] for r in accepted)<.24 and max(r[0] for r in accepted)>shot['end']-shot['start']-.35):
            anchors.append(sorted(accepted))
    if len(anchors)==1:
        return anchors[0]
    return []


def _start_fragment(file,raw,target):
    """Bridge a short occlusion only if flow leads back to the first face."""
    rows = _direct(raw,target)
    if (len(rows)<5 or not .4<rows[0][0]<1.8
            or rows[-1][0]<raw['end']-raw['start']-.3
            or any(b[0]-a[0]>.36 for a,b in zip(rows,rows[1:]))):
        return
    early = []
    for key in raw.get('observed',{}):
        first = _direct(raw,key)
        if first and first[0][0]<=.04 and first[-1][0]<rows[0][0]:
            early.append(first)
    if not early:
        return
    trace = _trace(file,raw['start'],raw['end'],tuple(map(tuple,rows)))
    if not trace:
        return
    _,x,y,w,h,_ = trace[0]
    matches = []
    for first in early:
        u,v = _centers(first[0])
        if (abs(x-u)<.5*w and abs(y-v)<.5*h and .65*h<first[0][4]<1.5*h
                and .65*w<first[0][3]<1.5*w):
            matches.append(first)
    if len(matches)==1:
        return matches[0]+rows


def recover(views,shot,pid,target,base):
    raw = views.raw[shot['id']]
    file = views.files.get(shot.get('video'))
    if (not file or shot['role']!='main' or not raw.get('tracking') or len(base)>1 or
            shot['id'] in views.manual or
            raw.get('view',{}).get('cuts') or shot['end']-shot['start']>9 or
            any(b.get('manual') for b in shot.get('bodies',()))):
        return
    group = raw.get('distant_group')
    if group and target not in shot['people']:
        if len(views.groups)>16 or len(shot.get('hold_ids',{}))>1:
            return
        key = _group(raw,shot,pid,views,views.files,base)
        if not key:
            return _separate(raw,target,base)
        if key in views.blocked or key in views.conflicts.get(pid,()):
            return
        rows = _direct(raw,key)
    elif group:
        return _separate(raw,target,base)
    elif not base or any(r[3:]==[1.,1.] for path in base for r in path):
        rows = _fragment(raw,shot,target,pid)
        if (not rows and target==pid and base and base[0][0][3:]==[1.,1.]
                and not shot.get('hold_ids') and not shot.get('guard')):
            rows = _start_fragment(file,raw,target)
    else:
        return
    if not rows:
        return
    trace = _trace(file,shot['start'],shot['end'],tuple(map(tuple,rows)))
    if not trace:
        return
    # Never join two fragments by jumping from one side of a shot to
    # the other, even if a coarse body box included both observations.
    if any(abs(a[1]-b[1])>.65*max(a[3],b[3]) or abs(a[2]-b[2])>.65*max(a[4],b[4])
           for a,b in zip(trace,trace[1:])):
        return
    from .mosaic import _key
    result = []
    for i,(t,x,y,w,h,age) in enumerate(trace):
        window = trace[max(0,i-2):i+3]
        dx = w*(.92 if group else 1.02)
        dy = h*(.87 if group else 1.)
        if age>.25:
            dx *= 1.12
            dy *= 1.12
        result.append(_key(t,min(r[1] for r in window)-dx,min(r[2] for r in window)-dy,
                           max(r[1] for r in window)+dx,max(r[2] for r in window)+dy))
    return [result]

