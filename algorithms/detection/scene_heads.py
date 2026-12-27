"""Short, crowded takes. Bridge fragmented face groups with a head path.

Only geometry survives import. Never merge people or infer that someone left
because the head model missed them. Losing a competition means abstaining.
"""
import math
from itertools import combinations

import cv2
import numpy as np

from . import motion_heads
from .mask_links import _local
from .return_evidence import _colour, _proposals
from .return_tracks import _clip, _covered

_HZ = 5


def _direct(shot, pid):
    times = set(shot.get("observed", {}).get(pid, ()))
    for t, x, y, w, h in shot.get("tracks", {}).get(pid, ()):
        if t in times:
            yield t, x+w/2, y+h/2, h


def _seeds(shots):
    if (sum(bool(s.get("distant_group")) for s in shots) < 2
            or any(s.get("motion_masks") or s.get("return_masks") for s in shots)
            or sum(s.get("cut") == "hard" for s in shots) > 1
            or len(shots[0].get("observed", {})) < 10):
        return {}
    seeds = {}
    for pid, times in shots[0]["observed"].items():
        if len(times) < 6 or times[0] > .2:
            continue
        first = next(_direct(shots[0], pid), None)
        if first and first[3] >= .06:
            _, x, y, h = first
            seeds[pid] = (1280*x, 720*y, 720*h)
    return seeds if 2 <= len(seeds) <= 8 else {}


def _same_view(thumbs, shots):
    # A passer-by can trigger a cut. Only bridge it if the original
    # background returns and a face group survives on both sides.
    for prev, shot in zip(shots, shots[1:]):
        if shot.get("cut") == "interval":
            continue
        i = round(shot["start"]*_HZ)
        if i < 3 or i+4 >= len(thumbs):
            return False
        diff = cv2.absdiff(thumbs[i-3], thumbs[i+4])
        if (np.median(diff) > 30 or diff.mean() > 40
                or not any(len(times) >= 4 and len(prev.get("observed", {}).get(k, ())) >= 4
                           for k, times in shot.get("observed", {}).items())):
            return False
    return True


def _observe(file, duration, shots):
    net = motion_heads._network()
    cap = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG)
    frames, thumbs = [], []
    try:
        total = math.ceil(duration*_HZ-1e-5)
        for _ in range(1+math.ceil(120*duration)):
            if len(frames) == total or not cap.grab():
                break
            time = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            stamp = len(frames)/_HZ
            if not math.isfinite(time) or time-stamp > .05:
                return
            if time < stamp-1e-5:
                continue
            ok, image = cap.retrieve()
            if not ok:
                return
            thumbs.append(cv2.resize(image, (48, 27), interpolation=cv2.INTER_AREA))
            raw = cv2.resize(image, (1280, 720))
            frames.append([q+_colour(raw, q) for q in _proposals(net, image)
                           if q[4] > 20 and q[0] >= .28])
        if len(frames) == total and _same_view(thumbs, shots):
            return frames
    finally:
        cap.release()


def _trace(frames, centre):
    paths = []
    for t, row in enumerate(frames):
        if not paths:
            if t > 2:
                return {}
            # Proposals contain confidence, cx, cy, width, height, then colour cues.
            valid = [q for q in row if math.dist(q[1:3], centre[:2]) < q[4]*.52
                     and centre[2] < q[4] < 2.3*centre[2]]
            if valid:
                paths.append((t, max(valid, key=lambda q: q[0])))
            continue
        last_t, last = paths[-1]
        dt = t-last_t
        if dt > 14:
            break
        dx = dy = 0
        if len(paths) > 1 and last_t == paths[-2][0]+1:
            previous = paths[-2][1]
            dx, dy = last[1]-previous[1], last[2]-previous[2]
        choices = []
        for q in row:
            h = (q[4]+last[4])/2
            change = abs(math.log(q[4]/last[4]))
            dist = math.dist(q[1:3], last[1:3])/h
            if change > .40 or dist > min(2.12, .66+.45*dt):
                continue
            if dt > 1 and q[4] > last[4]*1.25:
                continue
            # Disallow jumping to a visible neighbour with a closer past observation.
            if any(math.dist(x[1:3], last[1:3]) > .5*h
                   and math.dist(x[1:3], q[1:3]) < min(.45, dist*.8)*h
                   and abs(x[5]-q[5])+12 < abs(last[5]-q[5])
                   for past in frames[max(0, last_t-2):last_t+1] for x in past):
                continue
            shade = abs(q[5]-last[5])*.012+abs(q[7]-last[7])*.012
            err = math.hypot(q[1]-last[1]-.6*dx, q[2]-last[2]-.6*dy)/h
            cost = err+change*2+shade*.55+.25*dist-q[0]*.50
            if cost < 1.28+.19*min(7, dt):
                choices.append((cost, q))
        if choices:
            paths.append((t, min(choices)[1]))
    return dict(paths)


def _entry(path, i):
    before = [j for j in path if j < i]
    if not before:
        return math.inf
    j = max(before)
    a, b = path[j], path[i]
    return (math.dist(a[1:3], b[1:3])/a[4] + .4*(i-j-1)
            + 2*abs(math.log(b[4]/a[4])) + .012*abs(b[5]-a[5]))


def _collisions(paths):
    """Two shared observations, even if separated, trigger an ownership check."""
    lost = set()
    for (pid, a), (other, b) in combinations(paths.items(), 2):
        shared = [i for i in a if a[i] == b.get(i)]
        if len(shared) < 2:
            continue
        ca, cb = _entry(a, shared[0]), _entry(b, shared[0])
        if not ca+.35 < cb:
            lost.add(pid)
        if not cb+.35 < ca:
            lost.add(other)
    return lost


def _box(q):
    _, x, y, w, h = q[:5]
    # Include the chin and allow extra lateral motion for distant profiles.
    dx = max(.48*h, .55*w, 26) + (4 if h < 70 else 0)
    left, right = max(0., x-dx), min(1280., x+dx)
    top, bottom = max(0., y-.30*h), min(720., y+.80*h)
    return [left/1280, top/720, (right-left)/1280, (bottom-top)/720]


def _validated(shots, pid, trace, length):
    if (len(trace) < .72*length or max(trace, default=-1) < length-_HZ
            or not trace or min(trace) > 1):
        return
    path = [[i/_HZ, *_box(q)] for i, q in trace.items()]
    rows = [_clip(0., shots[-1]["end"], path, s) for s in shots]
    if not all(rows):
        return
    hits = errors = 0
    for s, row in zip(shots, rows):
        for t, x, y, _ in _direct(s, pid):
            if _covered([row], t, x, y):
                hits += 1
                continue
            # A short misclassification far from a well-supported continuous
            # head track can be an impostor. Never ignore a conflict at a gap.
            i = round((s["start"]+t)*_HZ)
            q = trace.get(i)
            if (hits < 6 or not q or q[0] < .55 or i-1 not in trace or i+1 not in trace
                    or math.dist((1280*x, 720*y), q[1:3]) < 1.4*q[4]):
                return
            errors += 1
            if errors > 4 or errors > .20*hits:
                return
    if hits >= 6:
        return rows


def _closeup(previous, shot):
    """An opening match followed by fragmented IDs in a single close-up.

    Only cover one compact column with dense, non-overlapping observations.
    A gap, a second subject or a discontinuity leaves the original guard.
    """
    if (shot.get("cut") != "hard" or shot.get("view", {}).get("simultaneous") != 1
            or shot.get("motion_masks") or shot.get("return_masks")
            or not 1 <= shot["end"]-shot["start"] <= 12):
        return
    faces = sorted((t, pid, x, y, h) for pid in shot.get("observed", {})
                   for t, x, y, h in _direct(shot, pid))
    if len(faces) < 12 or len({f[1] for f in faces}) < 3:
        return
    t0, owner, x0, _, h0 = faces[0]
    duration = shot["end"]-shot["start"]
    if (t0 > .1 or h0 < .20 or duration-faces[-1][0] > .28
            or len(previous.get("observed", {}).get(owner, [])) < 4
            or any(abs(x-x0) > .10 or h < .12 for _, _, x, _, h in faces)
            or any(not 0 < b[0]-a[0] <= .28 or abs(a[3]-b[3]) > .38
                   for a, b in zip(faces, faces[1:]))):
        return
    scale = float(np.median([h for _, _, _, _, h in faces]))
    if scale < .22:
        return
    path = []
    for t, _, x, y, h in faces:
        # Pad fast vertical movements through a bow and rapid recovery.
        pad = max(h, scale)
        neighbours = [v for u, _, _, v, _ in faces if abs(t-u) <= .24]
        top = max(0., min(neighbours)-.74*pad)
        bottom = min(1., max(neighbours)+.74*pad)
        dx = .69*pad*720/1280
        left, right = max(0., x-dx), min(1., x+dx)
        path.append([t+shot["start"], left, top, right-left, bottom-top])
    row = _clip(shot["start"], shot["end"], path, shot)
    if row:
        shot.setdefault("return_masks", {})[owner] = [row]


def prepare(doc, folder, progress):
    if len(doc["videos"]) != 1:
        return
    video, shots = doc["videos"][0], doc["shots"]
    if (video.get("role") != "main" or not 0 < video["duration"] <= 60
            or video.get("height", 0) < 720 or video.get("width", 0)*9 != video["height"]*16):
        return
    for previous, shot in zip(shots, shots[1:]):
        _closeup(previous, shot)
    seeds = _seeds(shots)
    if not seeds:
        return
    file = _local(folder.resolve(), video.get("proxy"), r"proxy/[A-Za-z0-9_-]+\.mp4")
    if not file:
        return
    progress(.999, "核对密集人群中的交叉遮挡")
    try:
        frames = _observe(file[0], video["duration"], shots)
        if not frames:
            return
        paths = {pid: _trace(frames, centre) for pid, centre in seeds.items()}
        lost = _collisions(paths)
        for pid, path in paths.items():
            if pid in lost:
                continue
            rows = _validated(shots, pid, path, len(frames))
            if rows:
                for s, row in zip(shots, rows):
                    s.setdefault("return_masks", {})[pid] = [row]
    except (ImportError, OSError, RuntimeError, ValueError, cv2.error):
        return

