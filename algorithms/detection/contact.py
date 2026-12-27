"""Reacquire distinctive moving heads in short, fragmented contact shots.

All comparisons are within a single import. Only reviewable mask paths are
saved. A cut ends a track even if the editor did not split the shot there.
"""
import math

import cv2
import numpy as np

from . import motion_heads
from .mask_links import _local
from .return_evidence import _proposals
from .return_tracks import _clip, _covered

_RATE = 2.5
_SIZE = (640, 360)


def _profile(image, q):
    """Relative illumination of the upper, middle and lower parts of a head."""
    _, x, y, w, h = q
    x1, y1, x2, y2 = [round(z/2) for z in (x-.36*w, y-.45*h, x+.36*w, y+.46*h)]
    patch = image[max(y1, 0):y2, max(x1, 0):x2]
    if not patch.size:
        return np.zeros(3)
    patch = cv2.resize(patch, (12, 12), interpolation=cv2.INTER_AREA)
    return np.array([patch[:4].mean(), patch[4:9].mean(), patch[9:].mean()])


def _packed(net, a, b):
    # One square model input per two wide frames. Never accept a box
    # crossing the join. Map back to the 1280 x 720 tracking coordinates.
    pair = cv2.resize(np.vstack([a, b]), (640, 640), interpolation=cv2.INTER_LINEAR)
    rows = [[], []]
    for p, x, y, w, h in _proposals(net, cv2.cvtColor(pair, cv2.COLOR_GRAY2BGR)):
        j = int(y >= 360)
        v = 2*(y-j*360)
        if p > .26 and 25 < 2*h < 260 and h < v < 720-h and .40 < w/(2*h) < 1.55:
            rows[j].append([p, x, v, w, 2*h])
    return rows


def _faces(shots, pid):
    for shot in shots:
        direct = set(shot.get("observed", {}).get(pid, ()))
        for t, x, y, w, h in shot.get("tracks", {}).get(pid, ()):
            if t in direct:
                yield shot["start"]+t, (x+w/2)*1280, (y+h/2)*720, w*1280, h*720


def _seeds(shots):
    if (not shots or any(s.get("return_masks") or s.get("motion_masks") for s in shots)
            or not any(s.get("cut") == "hard" for s in shots)
            or not any(s.get("distant_group") or s.get("incomplete") for s in shots)):
        return {}
    seeds = {}
    for pid in shots[0].get("observed", {}):
        points = list(_faces(shots, pid))
        if (len(points) >= 3 and 0 <= points[0][0] <= .3 and points[0][4] >= 65
                and sum(t <= 1.2 for t, *_ in _faces(shots[:1], pid)) >= 3):
            seeds[pid] = points
    return seeds if len(seeds) <= 4 else {}


def _read(file, end, seeds, shots):
    cap = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG)
    try:
        if (not cap.isOpened() or (cap.get(cv2.CAP_PROP_FRAME_WIDTH),
                                  cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) != _SIZE):
            return
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 12 <= fps <= 60:
            return
        # Only keep compact gray frames. Use actual timestamps rather than
        # assuming the nominal frame rate, including for comparisons at cuts.
        times, images, samples = [], [], []
        cuts = {0., end} | {s["start"] for s in shots if s.get("cut") == "hard"}
        last = None
        owners = {}
        for _ in range(min(1801, math.ceil(60*end)+2)):
            ok, frame = cap.read()
            if not ok:
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not math.isfinite(t) or (times and not times[-1] < t <= times[-1]+.11):
                return
            if t >= end:
                break
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            small = image[::5, ::5]
            if last is not None and cv2.absdiff(small, last).mean() > 21:
                cuts.add(t)
            last = small
            if t >= len(samples)/_RATE-1e-5:
                samples.append(len(times))
            times.append(t)
            images.append(image)
            if t >= 1.25 and not owners:
                for pid, pts in seeds.items():
                    values = []
                    for stamp, x, y, w, h in pts:
                        if stamp > 1.2 or stamp >= min(v for v in cuts if v > 0):
                            break
                        i = min(range(len(times)), key=lambda k: abs(times[k]-stamp))
                        values.append(_profile(images[i], [1., x, y-.2*h, w*1.32, h*1.43]))
                    if len(values) < 3:
                        continue
                    ref = np.median(values, axis=0)
                    if (ref[0]-ref[1] > 18 and ref[0]-ref[2] > 23
                            and np.median(np.abs(values-ref)) < 14):
                        owners[pid] = ref
                if len(owners) != 1:
                    return
        if (not owners or not times or not 0 <= times[0] <= .05 or end-times[-1] > .11
                or len(cuts) > 14 or len(samples) < 6):
            return
        return times, images, samples, sorted(cuts), owners
    finally:
        cap.release()


def _detect(images, samples):
    net = motion_heads._network()
    result = {}
    for i in range(0, len(samples), 2):
        pair = samples[i:i+2]
        rows = _packed(net, images[pair[0]], images[pair[-1]])
        for idx, row in zip(pair, rows):
            result[idx] = row
    return result


def _rank(image, row, ref, height, min_score=.30):
    candidates = []
    for q in row:
        p, _, _, w, h = q
        if p < min_score or not max(40, .48*height) <= h <= 2*height:
            continue
        a, b, c = _profile(image, q)
        # Discount common exposure changes. Contrast, head size and movement
        # must agree across several observations for a new shot to be used.
        if (abs(a-ref[0]) > 42 or a-b < .28*(ref[0]-ref[1])
                or a-c < .39*(ref[0]-ref[2]) or abs(b-c) > 40):
            continue
        distance = abs(a-ref[0])*.006 + abs(a-b-ref[0]+ref[1])*.012 + abs(a-c-ref[0]+ref[2])*.009
        rank = p - distance*.65
        if rank > -.08:
            candidates.append((float(rank), q))
    return sorted(candidates, reverse=True)


def _anchors(times, images, raw, ref, points, start, end, ranked=None):
    rows = []
    for i, row in raw.items():
        if not start <= times[i] < end:
            continue
        choices = ([item for item in ranked[i] if item[1][0] >= .30]
                   if ranked is not None else _rank(images[i], row, ref, points[0][4]))
        if not choices:
            continue
        best, q = choices[0]
        if any(best-v < .035 and math.dist(q[1:3], other[1:3]) > q[4]*.6
               for v, other in choices[1:]):
            continue
        rows.append((i, q, best))
    groups = []
    for i, q, value in rows:
        if groups:
            j, a, _ = groups[-1][-1]
            dt = times[i]-times[j]
            if (dt < .84 and abs(math.log(q[4]/a[4])) < .45
                    and math.dist(q[1:3], a[1:3]) < max(a[4], q[4])*(.45+2.5*dt)):
                groups[-1].append((i, q, value))
                continue
        groups.append([(i, q, value)])
    kept = []
    for group in groups:
        direct = sum(any(abs(times[i]-t) < .18 and math.dist(q[1:3], (x, y)) < q[4]*.6
                         for t, x, y, _, _ in points) for i, q, _ in group)
        if direct < 2:
            if (len(group) < 3 or sum(value > .28 for _, _, value in group) < 2
                    or max(q[0] for _, q, _ in group) < .54):
                continue
            xy = np.asarray([q[1:3] for _, q, _ in group])
            if np.linalg.norm(np.ptp(xy, axis=0)) < .75*np.median([q[4] for _, q, _ in group]):
                continue
        kept.append([(i, q) for i, q, _ in group])
    return kept


def _turn(a, b, center, offsets, window):
    """Retry a split motion field on a denser grid during a rotation."""
    x, y = center
    radius = int(window*1.9)
    ox, oy = max(0, round(x)-radius), max(0, round(y)-radius)
    right, bot = int(x+radius+1), int(y+radius+1)
    a, b = a[oy:bot, ox:right], b[oy:bot, ox:right]
    src = (center + offsets - (ox, oy)).astype(np.float32)
    arg = dict(winSize=(window, window), maxLevel=2)
    dst, ok, err = cv2.calcOpticalFlowPyrLK(a, b, src, None, **arg)
    back, good, _ = cv2.calcOpticalFlowPyrLK(b, a, dst, None, **arg)
    valid = ((ok & good).ravel() != 0) & (np.linalg.norm(src-back, axis=1) < 2.5)
    mov = (dst-src)[valid & (err.ravel() < 35)]
    if len(mov) < 6:
        return
    delta = np.median(mov, axis=0)
    support = np.linalg.norm(mov-delta, axis=1) < 4.
    if support.sum() >= max(6, .40*len(mov)) and np.linalg.norm(delta) < 1.5*window:
        return center + delta, int(support.sum())


def _follow(images, times, i, q, direction, lo, hi, evidence=None):
    """Extend from a confirmed anchor with forward/backward optical flow."""
    from .return_flow import _step
    h = q[4]
    centre = np.array(q[1:3], np.float32)*.5
    offsets = np.array([(a*h/2, b*h/2) for a in (-.22, -.11, 0, .11, .22)
                        for b in (-.25, -.125, 0, .125, .25)], np.float32)
    window = max(11, min(21, int(h*.20) | 1))
    grid = np.linspace(-.15, .15, 7)
    dense = np.array([(a*h, b*h) for a in grid for b in grid], np.float32)
    path = {}
    confirmed = i
    large = direction > 0 and h >= 120
    support = 1 if q[0] >= .36 else 0
    for j in range(i+direction, len(times) if direction > 0 else -1, direction):
        # After landing, a large inverted head can stay below the detection
        # threshold for several seconds. Two independent matches on the
        # moving path allow a longer, speed-limited continuation.
        coast = large and support >= 2
        limit = 2.8 if coast else (1.25 if large else 1.)
        if (not lo <= times[j] < hi or abs(times[j]-times[confirmed]) > limit
                or abs(times[j]-times[i]) > (4.4 if coast else 1.85)):
            break
        step = _step(images[j-direction], images[j], centre, offsets, window)
        if step is None:
            step = _turn(images[j-direction], images[j], centre, dense, max(9, int(h*.215) | 1))
        if step is None:
            break
        if (abs(times[j]-times[confirmed]) > 1. and
                math.dist(step[0], centre) > .12*h):
            break
        centre = step[0]
        if not (.1*h < centre[0] < 640-.1*h and .1*h < centre[1] < 360-.1*h):
            break
        # A weak head detection can confirm a trajectory within this shot.
        # It can never start one or redirect motion towards another person.
        if evidence:
            for v, box in evidence.get(j, ()):
                distance = math.dist(centre*2, box[1:3])/h
                if (.68*h < box[4] < 1.42*h and distance < .35 and
                        (v > .12 or (large and distance < .15))):
                    confirmed = j
                    support += int(v > .02)
                    break
        path[j] = centre[0]*2, centre[1]*2, h
    return path


def _box(x, y, h, pad):
    # In close contact the chin can point up as well as down. Allow for
    # either orientation on large heads without enlarging distant masks.
    dx = (.61+pad)*h
    left, right = max(0., x-dx), min(1280., x+dx)
    tilt = min(.28, max(0., (h-90)*.006))
    top, bottom = max(0., y-(.54+tilt+pad)*h), min(720., y+(.82+pad)*h)
    return [left/1280, top/720, (right-left)/1280, (bottom-top)/720]


def _dense(images, times, group, lo, hi, evidence=None):
    """Use motion from the nearest supported endpoint. Abrupt acceleration
    can invalidate linear interpolation even for two correct head boxes.
    """
    choices = {}
    for k, (i, q) in enumerate(group):
        choices[i] = 0., (q[1], q[2], q[4])
        for step in (-1, 1):
            left, right = lo, hi
            if 0 <= k+step < len(group):
                t = times[group[k+step][0]]
                if step < 0:
                    left = t
                else:
                    right = t
            for j, xyz in _follow(images, times, i, q, step, left, right, evidence).items():
                distance = abs(times[i]-times[j])
                if j not in choices or distance < choices[j][0]:
                    choices[j] = distance, xyz
    keys = sorted(choices)
    path = []
    for n, i in enumerate(keys):
        dt, (x, y, h) = choices[i]
        radius = min(.14 if h >= 120 else .34, dt*.42)
        # Never let a fast change of direction outrun the box next to a
        # flow gap. Expand both endpoints before a short interpolation.
        for j in keys[max(0, n-1):n]+keys[n+1:n+2]:
            if abs(times[i]-times[j]) > .09:
                radius = max(radius, .24)
        path.append([times[i], *_box(x, y, h, radius)])
    return max(lo, path[0][0]-.065), min(hi, path[-1][0]+.065), path


def _plan(shots, times, images, raw, ref, points, cuts):
    pieces = []
    evidence = {i: _rank(images[i], row, ref, points[0][4], .26) for i, row in raw.items()}
    for lo, hi in zip(cuts, cuts[1:]):
        groups = _anchors(times, images, raw, ref, points, lo, hi, evidence)
        if not groups:
            continue
        # Let either flank of a turn support the missing samples, even past
        # the midpoint. Do not interpolate long gaps between valid paths.
        anchors = [p for group in groups for p in group]
        a, b, path = _dense(images, times, anchors, lo, hi, evidence)
        start = 0
        for j in range(1, len(path)):
            if path[j][0]-path[j-1][0] > .14:
                pieces.append((a, path[j-1][0]+.065, path[start:j]))
                start, a = j, path[j][0]-.065
        pieces.append((a, b, path[start:]))
    if (not pieces or pieces[0][0] > .35 or sum(b-a for a, b, _ in pieces) < .30*cuts[-1]):
        return {}
    result = {}
    for shot in shots:
        rows = []
        start, stop = shot["start"], shot["end"]
        cursor = start
        for a, b, path in pieces:
            cropped = _clip(a, b, path, shot)
            if not cropped:
                continue
            if a > cursor+1e-6:
                rows.append(_clip(cursor, a, [[cursor, 0., 0., 1., 1.]], shot))
            rows.append(cropped)
            cursor = min(stop, b)
        if not rows:
            # The editor may split an uninterrupted take while the face is
            # hidden. Do not treat the short remainder as proof of absence.
            # A genuine cut (including one inside the previous shot) cancels it.
            if shot.get("cut") != "interval" or stop-start > 2.:
                continue
            previous = max((b for _, b, _ in pieces if b <= start), default=None)
            if (previous is None or start-previous > 2.5
                    or any(previous-1e-6 <= t < stop-1e-6 for t in cuts)):
                continue
        if cursor < stop-1e-6:
            rows.append(_clip(cursor, stop, [[cursor, 0., 0., 1., 1.]], shot))
        # A conflicting sighting always wins. Never infer an absence or
        # override a directly recognised face outside the proposed path.
        if all(_covered(rows, t-start, (x+u*w)/1280, (y+v*h)/720)
               for t, x, y, w, h in points if start <= t < stop
               for u in (-.45, .45) for v in (-.45, .45)):
            result[shot["id"]] = rows
    return result


def prepare(doc, folder, progress):
    """Optional single-source rescue of a repeatedly observed opening face."""
    if len(doc["videos"]) != 1:
        return
    video, shots = doc["videos"][0], doc["shots"]
    if (video.get("role") != "main" or not 3 <= video.get("duration", 0) <= 30
            or video.get("height", 0) < 360 or video.get("width", 0)*9 != video["height"]*16):
        return
    seeds = _seeds(shots)
    if not seeds:
        return
    file = _local(folder.resolve(), video.get("proxy"), r"proxy/[A-Za-z0-9_-]+\.mp4")
    if not file:
        return
    try:
        evidence = _read(file[0], video["duration"], seeds, shots)
        if not evidence:
            return
        times, images, samples, cuts, owners = evidence
        progress(.999, "复核快速翻转和遮挡后的头部位置")
        heads = _detect(images, samples)
        for pid, ref in owners.items():
            saved = _plan(shots, times, images, heads, ref, seeds[pid], cuts)
            for s in shots:
                if s["id"] in saved:
                    s.setdefault("return_masks", {})[pid] = saved[s["id"]]
    except (ImportError, OSError, ValueError, RuntimeError, cv2.error):
        return


