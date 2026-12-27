"""Infer bounded off-screen intervals from direct, same-person evidence.

Detection gaps alone are never proof of absence. Replace whole-screen gaps
only for a verified entrance or two well-supported trips to the boundary.
"""
from bisect import bisect_left, bisect_right
from functools import lru_cache

import cv2
import numpy as np


def _edge_motion(rows, seen, t, direction):
    """Look inward from either end of a gap. Return side and travel time."""
    lo, hi = sorted((t, t + .52*direction))
    run = rows[bisect_left(rows, lo-.000001, key=lambda r:r[0]):
               bisect_right(rows, hi+.000001, key=lambda r:r[0])][::direction]
    if (len(run) < 3 or abs(run[0][0]-t) > .13 or
            any(abs(a[0]-b[0]) > .24 for a,b in zip(run,run[1:]))):
        return
    direct = [r for r in run if r[0] in seen]
    if len(direct) < 2 or abs(direct[0][0]-t) > .24:
        return
    first = run[0]
    for axis, sign in ((1,1),(1,-1),(2,1),(2,-1)):
        def distance(r):
            return r[axis] if sign == 1 else 1-r[axis]-r[axis+2]
        size = first[axis+2]
        edge = distance(first)
        if not .012 <= size <= .65 or edge > min(.055, .55*size):
            continue
        # A static face at the edge, jitter or a sudden ID jump is not a trip
        # out of the picture. Check center motion as well as box proximity.
        centers = [distance(r) + .5*r[axis+2] for r in run]
        delta = centers[-1]-centers[0]
        travel = abs(run[-1][0]-first[0])
        if (travel < .14 or delta < max(.032,.4*size) or
                centers[1] < centers[0]-.008 or
                sum(max(0, a-b) for a,b in zip(centers,centers[1:])) > .28*delta or
                max(b-a for a,b in zip(centers,centers[1:])) > .85*delta):
            continue
        # Keep covering a clipped head while it traverses the edge. If the
        # motion is too slow to clear the frame, no interval will be opened.
        padding = max(.12, (max(0.,edge)+size)*travel/delta)
        return axis, sign, padding


def _guard(row, side, stamp):
    """Extend the existing padded box to the border during partial visibility."""
    _,x,y,w,h = row
    axis,sign,_ = side
    if axis == 1:
        if sign == 1:
            x,w = 0.,x+w
        else:
            w = 1.-x
    elif sign == 1:
        y,h = 0.,y+h
    else:
        h = 1.-y
    return [stamp,round(x,6),round(y,6),round(w,6),round(h,6)]


def _overlaps(a, b, spans):
    return any(left < b and (right is None or right > a) for left,right in spans)


def _ambiguous(others, a, b, before, after):
    # A neighboring unidentified track taking over the outgoing or incoming
    # location may be an identity split. Keep the original safety mask there.
    for row in others:
        if not a <= row[0] < b:
            continue
        for stamp,box in ((a,before),(b,after)):
            if abs(row[0]-stamp) > .35:
                continue
            _,x,y,w,h = box
            if x <= row[1]+row[3]/2 <= x+w and y <= row[2]+row[4]/2 <= y+h:
                return True
    return False


def _proxy_interval(proxy, start, before, after, *, entering=False):
    # Only the immutable local proxy is sampled. Never read client-provided
    # segment paths or persist extracted frames.
    try:
        file = proxy.resolve(strict=True)
        if not proxy.is_absolute() or proxy != file or not file.is_file():
            return None
        info = file.stat()
        return _quiet(file, info.st_mtime_ns, info.st_size, start, tuple(before), tuple(after), entering)
    except (OSError,RuntimeError,cv2.error,ValueError):
        return None


def _entry_time(reader, fps, start, face, guard):
    """Confirm a quiet opening and progressive change from the same edge.

    Read every proxy frame up to the first detection. Mirror right-side
    entrances for the test only. Permit motion of shoulders near the border
    shortly before the head, but never pan, cut or skip over missing frames.
    """
    if not 12 <= fps <= 120:
        return
    first, x, y, w, h = face
    mirror = x > .5
    width = round(192 * (1-x if mirror else x+w))
    top, bottom = round(144*y), round(144*(y+h))
    border = round(192*guard[3])
    if not 7 <= width <= border <= 76 or bottom-top < 8:
        return
    reader.set(cv2.CAP_PROP_POS_MSEC, max(0.,start-.25)*1000)
    previous = onset = base = None
    growth = []
    for _ in range(600):
        ok, frame = reader.read()
        if not ok:
            return
        t = round(reader.get(cv2.CAP_PROP_POS_MSEC)/1000-start,6)
        if t < 0:
            if previous is not None:
                return
            continue
        gray = cv2.cvtColor(cv2.resize(frame,(192,144),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
        if mirror:
            gray = gray[:,::-1]
        if base is None:
            # Require plain background where the face crosses the edge.
            # Ignore the outermost column (common encoded border artifact).
            if t > .5/fps or gray[top:bottom,1:max(4,width//2)].std() > 10:
                return
            base = gray
        elif not .5 < (t-previous)*fps < 1.5:
            return
        previous = t
        diff = cv2.absdiff(gray,base)
        background = diff[:,border:]
        if background.mean() > 4.5 or (background > 48).mean() > .001:
            return
        head = diff[top:bottom,:width] > 32
        area = head.mean()
        if onset is None and ((diff[:,:border] > 40).mean() > .005 or area > .02):
            onset = t
        if area > .04 or growth:
            if (head[:,:2].mean() < .25 or (growth and area < growth[-1]-.08)
                    or (not growth and (area > .45 or onset is None or t-onset > .16))):
                return
            growth.append(area)
        if t >= first:
            if (t-first > .5/fps or len(growth) < 3 or growth[-1] < .65 or
                    sum(v-u > .05 for u,v in zip(growth,growth[1:])) < 2):
                return
            # Start protection at least one source interval before motion.
            return round(onset-max(.04,1/fps),6)


@lru_cache(maxsize=256)
def _quiet(file, modified, size, start, before, after, entering=False):
    """Verify frame boundaries once even if the editor replans many times."""
    from algorithms.detection.mask_reentry import quiet_edges

    reader = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_N_THREADS, 2, cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 2000,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000])
    try:
        fps = reader.get(cv2.CAP_PROP_FPS)
        if not reader.isOpened() or not 0 < fps <= 240:
            return None
        if entering:
            return _entry_time(reader,fps,start,before,after)
        lo,hi = before[0],after[0]
        reader.set(cv2.CAP_PROP_POS_MSEC, max(0,start+lo-.25)*1000)
        stamps, samples = [], []
        for _ in range(1800):
            ok,frame = reader.read()
            if not ok:
                return None
            t = round(reader.get(cv2.CAP_PROP_POS_MSEC)/1000-start,6)
            if t < lo:
                continue
            if (not stamps and t > lo+.05) or (stamps and not 0 < t-stamps[-1] <= max(.12,1.8/fps)):
                return None
            stamps.append(t)
            h,w = frame.shape[:2]
            pair = []
            for _,x,y,a,b in (before,after):
                patch = frame[round(y*h):round((y+b)*h),round(x*w):round((x+a)*w)]
                if patch.size == 0:
                    return None
                pair.append(cv2.resize(patch,(16,16),interpolation=cv2.INTER_AREA))
            samples.append(pair)
            if t>=hi:
                return quiet_edges(stamps,np.asarray(samples))
    finally:
        reader.release()


def _opening(raw, shot, pid, path, proxy, rows, seen):
    """Replace only an unsupported leading pair, never an interior loss."""
    if (proxy is None or len(path)<3 or not rows or path[0][0]!=0
            or path[0][3:]!=[1.,1.] or path[1][3:]!=[1.,1.]
            or path[2][3:]==[1.,1.] or shot.get("distant_group")
            or shot.get("view",{}).get("simultaneous",1)>1):
        return
    first = rows[0][0]
    if not .36 < first <= 4 or first!=path[2][0] or first not in seen:
        return
    side = _edge_motion(rows,seen,first,1)
    if not side or side[0]!=1:
        return
    if (any(r[0]<first for track in raw.get("tracks",{}).values() for r in track)
            or any(_overlaps(0,first,spans) for spans in raw.get("support",{}).values())):
        return
    # A held body may be a fragment of this same entrance. It cannot
    # justify removing a mask where it appeared earlier or has no anchor.
    held = {who for who,ids in shot.get("hold_ids",{}).items() if pid in ids}
    confirmed = set()
    for body in shot.get("bodies",()):
        track = body["path"]
        if (not track.get("points") or any(r[0]<first for r in track["points"])
                or _overlaps(0,first,track.get("support",()))):
            return
        if body["owner"] in held:
            if body.get("anchor")!=pid:
                return
            confirmed.add(body["owner"])
    if held != confirmed:
        return
    guard = _guard(path[2],side,0.)
    show = _proxy_interval(proxy,shot["start"],rows[0],guard,entering=True)
    if show is None or show < .2 or not .75*side[2] <= first-show <= .75:
        return
    return [guard,_guard(path[2],side,path[1][0])] + path[2:], [[0.,show]]


def automatic(raw, shot, pid, path, proxy=None):
    """Return adjusted geometry, [off,on) windows and resume markers."""
    if (pid not in shot["people"] or shot.get("view",{}).get("cuts")
            or not any(r[3:]==[1.,1.] for r in path)):
        return path, [], []
    faces = raw.get("tracks",{}).get(pid,[])
    sources = [(sorted(faces),set(raw.get("observed",{}).get(pid,())))]
    path, windows = _opening(raw,shot,pid,path,proxy,*sources[0]) or (path,[])
    if any(pid in ids for ids in shot.get("hold_ids",{}).values()):
        return path, windows, [b for _,b in windows]
    spans = list(raw.get("support",{}).get(pid,()))
    for body in shot.get("bodies",()):
        if body["owner"] != pid:
            continue
        entry = body["path"]
        spans.extend(entry.get("support",()))
        if body.get("manual") or body.get("method") in ("face","joint"):
            sources.append((sorted(entry["points"]),set(entry.get("observed",()))))
    others = [r for who,rows in raw.get("tracks",{}).items() if who!=pid for r in rows]
    result, start = [], 0
    for i in range(1,len(path)-2):
        # _follow places two whole-screen keys inside every unsupported gap.
        before,first,last,after = path[i-1:i+3]
        if (first[3:] != [1.,1.] or last[3:] != [1.,1.] or
                before[3:] == [1.,1.] or after[3:] == [1.,1.]):
            continue
        a,b = before[0],after[0]
        for rows,seen in sources:
            left = _edge_motion(rows,seen,a,-1)
            right = _edge_motion(rows,seen,b,1)
            if not left or not right:
                continue
            hide,show = round(a+left[2],6),round(b-right[2],6)
            if proxy is not None:
                quiet = _proxy_interval(proxy,shot["start"],_guard(before,left,a),_guard(after,right,b))
                if not quiet:
                    continue
                hide,show = quiet
                # A motionless but still partially visible head can also
                # produce quiet pixels. Allow time to travel off both edges.
                if hide-a < .75*left[2] or b-show < .75*right[2]:
                    continue
            if (not first[0] < hide < show < last[0] or show-hide < .12
                    or _overlaps(hide,show,spans) or _ambiguous(others,hide,show,before,after)):
                continue
            windows.append([hide,show])
            result.extend(path[start:i])
            result.extend((_guard(before,left,first[0]),
                           _guard(before,left,round(show-.000001,6)),
                           _guard(after,right,show),
                           _guard(after,right,last[0])))
            start = i+2
            break
    result.extend(path[start:])
    return result, windows, [b for _,b in windows]
