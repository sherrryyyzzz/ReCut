"""Project-local audiovisual cues for choosing an already approved angle.

Use the original face observations, never body-assignment rectangles. Motion
of the mouth relative to an aligned upper face supports a speaking shot only
during voiced intervals on the main clock. A head lift or nod can support
a listener shot. Neither score identifies a person or admits an unsafe shot.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from math import isfinite
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

from ..detection.mask_links import _local
from .speech_cuts import _voice_track


_LOCK = Lock()
_WORKERS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="dialogue")
_GRID = np.float32([(x, y) for y in (15, 24, 33, 42) for x in (12, 22, 32, 42, 52)])
_ERRORS = (cv2.error, ValueError, OSError, RuntimeError, OverflowError)


def portrait_key(s):
    """In an approved view, distinguish the stable subject from a passer-by."""
    if (s.get("view") or {}).get("simultaneous") != 2 or s.get("distant_group"):
        return
    duration = s["end"]-s["start"]
    tracks = s.get("tracks",{})
    if len(tracks)<2 or duration<3:
        return
    for key,track in tracks.items():
        obs = s.get("observed",{}).get(key,())
        if (len(obs)<duration*3 or min(obs)>.4 or max(obs)<duration-.4 or
                not track or any(not .25 < x+w/2 < .75 or h<.14 for t,x,y,w,h in track)):
            continue
        left = min(x for _,x,_,_,_ in track)
        right = max(x+w for _,x,_,w,_ in track)
        if all(other==key or (rows and rows[-1][0]-rows[0][0]<duration*.5
               and all(x+w+.03<left or x-.03>right for _,x,_,w,_ in rows))
               for other,rows in tracks.items()):
            return key


def _observations(s):
    """Direct detections plus nearby interpolations on a close-up."""
    view = s.get("view") or {}
    duration = s["end"]-s["start"]
    dominant = portrait_key(s)
    if (view.get("cuts") != 0 or (view.get("simultaneous") != 1 and not dominant)
            or not .7 <= duration <= 40 or s.get("distant_group")):
        return ()
    rows = []
    for key, track in s.get("tracks", {}).items():
        if dominant and key!=dominant:
            continue
        observed = s.get("observed", {}).get(key, ())
        if len(observed) < 2:
            continue
        for t, x, y, w, h in track:
            if (0 <= t < duration and min(x,y,1-x-w,1-y-h) >= 0.
                    and w >= .09 and h >= .16 and .29 < w/h < 1.55
                    and any(abs(at-t) <= .14 for at in observed)):
                rows.append((t,x,y,w,h))
    direct = []
    for row in sorted(rows):
        if not direct or row[0]-direct[-1][0] >= .075:
            direct.append(row)
    # With the lower face outside a webcam tile, the presumed mouth may
    # actually be glasses or the nose. Abstain on a persistently clipped chin.
    if len(direct) < 5 or sum(y+h>=.985 for _,x,y,w,h in direct)*2 >= len(direct):
        return ()
    return tuple(direct)


def _mouth(model, img, box):
    """Refine the sampling position on profiles; never infer a new face."""
    x, y, w, h = box
    height, width = img.shape[:2]
    cx, cy = (x+w*.5)*width, (y+h*.5)*height
    size = round(1.6*max(h*height, w*width))
    patch = cv2.getRectSubPix(img, (size,size), (cx,cy))
    _, detections = model.detect(cv2.resize(patch,(160,160)))
    if detections is None or len(detections) != 1:
        return None
    face = detections[0]
    if not np.isfinite(face).all() or max(abs(face[:2]+face[2:4]/2-80)) > 24:
        return None
    mx, my = (face[10:12]+face[12:14])/2
    u, v = .5+(mx/160-.5)*size/(w*width), .5+(my/160-.5)*size/(h*height)
    if .03 < u < .97 and .50 < v < .90:
        return max(13, min(51, round(u*64))), max(46, min(69, round(v*80)))


def _register(a, b, mouth=None, ordinary=None):
    """Estimate upper-face translation, scale and roll. Reject turns and blur."""
    if cv2.meanStdDev(a[10:45, 7:57])[1][0,0] < 7 or cv2.meanStdDev(b[10:45, 7:57])[1][0,0] < 7:
        return
    matched, ok, err = cv2.calcOpticalFlowPyrLK(
        a, b, _GRID, None, winSize=(13, 13), maxLevel=1,
        criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 9, .025))
    valid = ok.ravel().astype(bool) & (err.ravel() < 12)
    if valid.sum() < 10:
        return
    d = matched-_GRID
    mid = np.median(d[valid], axis=0)
    valid &= ((d-mid)**2).sum(axis=1) < 3.5**2
    if valid.sum() < 10 or abs(mid).max() > 8:
        return
    # Least-squares similarity transform using only the inlier upper face.
    x, y = _GRID[valid], matched[valid]
    u, v = x.mean(axis=0), y.mean(axis=0)
    x, y = x-u, y-v
    scale = (x*x).sum()
    c = (x*y).sum()/scale
    s = (x[:, 0]*y[:, 1]-x[:, 1]*y[:, 0]).sum()/scale
    if not .9 < c < 1.1 or abs(s) > .11:
        return
    matrix = np.float32([[c, -s], [s, c]])
    warp = np.column_stack((matrix, v - matrix @ u))
    aligned = cv2.warpAffine(b, warp, (64, 80), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REFLECT_101)
    diff = aligned.astype(np.int16)-a
    residual = np.abs(diff-np.median(diff[10:45, 7:57]))
    base = residual[10:45, 7:57].mean()
    if base > 10:
        return
    mx,my = mouth or (32,60)
    lips = residual[my-8:my+10, mx-12:mx+12]
    # Guard against a tilt or exposure change affecting the whole face.
    nose = residual[my-18:my-8, mx-12:mx+12]
    excess = lips.mean()-max(1.18*base, .9*nose.mean(), 2.5)
    score = min(1., max(0., (excess-.5)/5.5))
    if ordinary is not None:
        ordinary.append(round(float(score),4))
    if mouth is not None:
        # In shadow, the entire lip ridge can span fewer intensity levels
        # than a well-lit cheek moves between frames. Compare against its
        # own contrast and frame noise, avoiding a bright profile outline.
        core = np.s_[my-3:my+10, mx-5:mx+5]
        mean, std = cv2.meanStdDev(a[core])
        contrast = std[0,0]
        if mean[0,0] < 43 and 2.5 < contrast < 11:
            if base > 2.6:
                return 0.
            band = residual[my-4:my+11, mx-8:mx+8]
            bridge = residual[my-15:my-4, mx-8:mx+8]
            local = .65*np.minimum(residual[core],8).mean() + .35*np.minimum(band,8).mean()
            noise = max(.8, .125*contrast, .91*base, .48*np.minimum(bridge,8).mean())
            score = min(.82, max(0., local-noise))
    return round(float(score), 4)


def _obstruction(gray):
    """A rigid horizontal edge traversing the mouth band, unlike the shorter lips."""
    delta = gray[44:73,3:61].astype(np.int16)-gray[40:69,3:61]
    # A sloping monitor can move by a few rows between the cheeks.
    for side in (delta,-delta):
        strong = cv2.dilate((side>20).astype(np.uint8),np.ones((5,1),np.uint8))
        if np.any((strong.mean(axis=1)>.82) & (strong[:,:10].mean(axis=1)>.6)
                  & (strong[:,-10:].mean(axis=1)>.6)):
            return True
    return False


def _read(cap, fps, origin, rows, current, model):
    """Sample the requested frames once, preserving the camera's clock."""
    signals = []
    last = None
    mouth, detected = None, -1.
    for t, x, y, w, h in rows:
        frame = round((origin+t)*fps)
        if frame < current or frame-current > fps*1.3:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, frame):
                break
            current = frame
        while current <= frame:
            if not cap.grab():
                return signals, current
            current += 1
        ok, img = cap.retrieve()
        if not ok:
            continue
        height, width = img.shape[:2]
        # Same minimum visible portrait as the ingestion pass. Small proxies
        # can still support a side view, but a tiny distant face cannot.
        if w*width < 36 or h*height < 48:
            continue
        face = img[round(y*height):round((y+h)*height), round(x*width):round((x+w)*width)]
        gray = cv2.resize(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), (64,80), interpolation=cv2.INTER_AREA)
        score = None
        ordinary = []
        cx, cy = x+w*.5, y+h*.5
        if last is not None:
            at, u, v, prior, old = last
            if (.06 <= t-at <= .26 and .77 <= h/prior <= 1.3
                    and max(abs(u-cx), abs(v-cy)) < .24*h):
                score = _register(old, gray, mouth, ordinary)
                if (score or any(ordinary)) and _obstruction(gray):
                    score *= .2
                    ordinary[0] *= .2
        if model is not None and (t-detected > .35 or score is None):
            mouth = _mouth(model, img, (x,y,w,h))
            detected = t
        signals.append((t, cx, cy, h, score, ordinary[0] if ordinary else None))
        last = t, cx, cy, h, gray
    return signals, current


def _calibrate(found):
    """Reserve the shadow correction for feeds lacking normal lip dynamics.

    Intermittent shadows on a readable face need no extra amplification.
    Both channels use the same alignment, obstruction and dropout masks.
    """
    valid=[v for rows in found.values() for *_,v in rows if v is not None]
    weak=len(valid)>=50 and sum(v>.18 for v in valid)<.09*len(valid)
    return {sid:[(*row[:4],row[4 if weak else 5]) for row in rows]
            for sid,rows in found.items()}


@lru_cache(maxsize=12)
def _scan(file, wanted):
    """Cache geometry and scalar motion only, keyed by proxy file and raw tracks."""
    cap = cv2.VideoCapture(str(file[0]), cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_N_THREADS, 2, cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 1500,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1500])
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if (not cap.isOpened() or not 10 <= fps <= 60
                or cap.get(cv2.CAP_PROP_FRAME_WIDTH)*cap.get(cv2.CAP_PROP_FRAME_HEIGHT) > 1280*720):
            return {}
        from ..detection.faces import _MODELS, _YUNET
        try:
            model = cv2.FaceDetectorYN.create(str(_MODELS/_YUNET), "", (160,160), .68, .3, 64)
        except _ERRORS:
            model = None
        found, current = {}, 0
        for start, sid, rows in wanted:
            found[sid], current = _read(cap, fps, start, rows, current, model)
        return _calibrate(found)
    finally:
        cap.release()


def _response(rows):
    """A small, sustained lift, nod or turn. Ignore isolated box jitter."""
    if len(rows) < 5 or any(b[0]-a[0] > .26 for a,b in zip(rows, rows[1:])):
        return 0.
    a = np.asarray([r[1:4] for r in rows])
    trajectory = np.median(np.stack([a[:-2], a[1:-1], a[2:]]), axis=0)
    x, y, h = trajectory.T
    unit = np.median(h)
    dx, dy = np.ptp(x)/unit, np.ptp(y)/unit
    if max(dx, dy) > .55 or np.ptp(h) > .30*unit:
        return 0.
    lift = (y[0]-min(y))/unit
    nod = (max(y)-max(y[0],y[-1]))/unit
    motion = max(lift/.115, nod/.065, min(.65, dx/.25))
    return float(min(1., max(0., (motion-.20)/.80)))


def _summarize(rows, start, length, track):
    windows = []
    n = max(1, round(length/.8))
    for k in range(n):
        lo, hi = k*length/n, (k+1)*length/n
        segment = [r for r in rows if lo <= r[0] < hi]
        vad = track[round((start+lo)*50):round((start+hi)*50)]
        voice = sum(vad)/max(1,len(vad))
        motion = []
        for t, *_, strength in segment:
            if strength is not None:
                j = round((start+t)*50)
                sound = track[max(0, j-5):j+6]
                motion.append(strength * min(1., sum(sound)/5))
        # Require repeated lip movement, rather than a single smile or breath.
        confidence = min(1., len(motion)/max(3., 6*(hi-lo)))
        active = sum(motion)/max(1,len(motion))
        sustained = sum(s > .18 for s in motion)
        speech = min(1., active/.37)*min(1., sustained/2)*min(1., voice/.6)
        neighborhood = [r for r in rows if lo-.22 <= r[0] < hi+.22]
        # Smiling listeners can move both head and lips. The director decides
        # which camera is speaking before weighting a possible cutaway.
        reaction = _response(neighborhood)*min(1., .4+voice)
        windows.append(dict(start=round(lo,4), end=round(hi,4), speech=round(speech,4),
                            confidence=round(confidence,4), voice=round(voice,4),
                            reaction=round(reaction,4)))
    def mean(key):
        return round(sum(w[key] for w in windows)/n, 4)
    def evidence(key):
        values = sorted((w[key]*w["confidence"] for w in windows), reverse=True)
        # Score a clear short response without letting it swamp a long speech.
        if key == "reaction":
            return round(.55*values[0]+.45*sum(values)/n, 4)
        return round(.22*values[0]+.78*sum(values)/n, 4)
    return dict(speech=evidence("speech"), reaction=evidence("reaction"),
                confidence=mean("confidence"), voice=mean("voice"), windows=windows)


def extract(doc, shots, folder):
    """Return per-shot and ~0.8 s local audiovisual cues; no persistent side effects."""
    folder = Path(folder).resolve()
    videos = doc.get("videos", ())
    if not 2 <= len(videos) <= 8 or len(shots) > 512:
        return {}
    track = _voice_track(doc, folder)
    if not track or not any(track):
        return {}
    ids = {s["id"] for s in shots}
    raw = {s["id"]:s for s in doc.get("shots", ())}
    groups, clocks = defaultdict(list), {}
    for sid, shot in raw.items():
        if sid not in ids or shot.get("exclude"):
            continue
        origin = shot if shot.get("role") == "main" else raw.get(shot.get("paired"))
        if not origin or origin.get("role") != "main":
            continue
        start = shot["start"]
        length = shot["end"]-start
        if (not isfinite(start) or start < 0 or not .7 <= length <= 40
                or origin["start"] < 0 or origin["start"]+length > len(track)/50+.08):
            continue
        observations = _observations(shot)
        if not observations:
            continue
        groups[shot["video"]].append((start, sid, observations))
        clocks[sid] = origin["start"], length
    if sum(len(rows) for group in groups.values() for _,_,rows in group) > 12000:
        return {}
    pending = []
    for video in videos:
        group = groups.get(video["id"])
        if not group:
            continue
        file = _local(folder, video.get("proxy"), r"proxy/[A-Za-z0-9_-]+\.mp4")
        if file:
            pending.append((file, tuple(sorted(group))))
    result = {}
    with _LOCK:
        jobs = [_WORKERS.submit(_scan, file, group) for file, group in pending]
        for job in jobs:
            try:
                found = job.result()
                for sid, rows in found.items():
                    score = _summarize(rows, *clocks[sid], track)
                    if score["confidence"] >= .15:
                        result[sid] = score
            except _ERRORS:
                continue
    return result
