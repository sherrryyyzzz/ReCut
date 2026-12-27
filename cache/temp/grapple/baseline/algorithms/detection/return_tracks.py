"""Reviewable mask paths for foreground departures and returns.
Only import-time head positions and relative visibility times are persisted.
"""
from collections import defaultdict
import math

import cv2
import numpy as np

from . import return_evidence, return_flow


def _tracks(candidates, min_shirt=.35):
    # Associate small distant head proposals with one-to-one motion gates.
    live, tracks = [], []
    for t, row in candidates:
        live = [p for p in live if t-p[-1][0] <= 10]
        row = [q for q in row if q[0] > .24 and 11 <= q[4] <= 29
               and q[10] >= min_shirt and .46 < q[3]/q[4] < 1.38]
        costs = []
        for j, path in enumerate(live):
            u, last = path[-1]
            for k, q in enumerate(row):
                dt = t-u
                scale = max(last[4], q[4])
                delta = math.hypot(q[1]-last[1], q[2]-last[2])/scale
                change = abs(math.log(q[4]/last[4]))
                if delta > 1.8+.62*dt or change > .46:
                    continue
                costs.append((delta/dt + .36*dt + abs(last[7]-q[7])*.022 + change - q[0], j, k))
        assigned = set()
        for _, j, k in sorted(costs):
            if k not in assigned and live[j][-1][0] < t:
                live[j].append((t, row[k]))
                assigned.add(k)
        for k, q in enumerate(row):
            if k not in assigned:
                path = [(t, q)]
                tracks.append(path)
                live.append(path)
    return tracks


def _anchors(frames, start, stop):
    """A single resemblance cannot restart a track."""
    votes = {}
    for i in range(start, stop):
        row = [q for q in frames[i] if q[-1] >= .43 and q[4] >= 40]
        if len(row) == 1:
            votes[i] = row[0]
    anchors = {}
    for i, q in votes.items():
        close = [v for j, v in votes.items() if abs(j-i) <= 5
                 and abs(math.log(q[4]/v[4])) < .4
                 and math.dist(q[1:3], v[1:3]) < q[4]*(.65+abs(j-i))]
        if len(close) >= 3 and max(v[-1] for v in close) >= .50:
            anchors[i] = q
    return anchors


def _walk(frames, seed, target):
    """Find a motion-consistent chain in either direction from a verified face."""
    i, q = seed
    sign = 1 if target > i else -1
    stack = [[(0., None, q, i, 0., 0.)]]
    for j in range(i+sign, target+sign, sign):
        layer = []
        for new in frames[j]:
            p, x, y, w, h = new[:5]
            if p < .30 or h < max(30, q[4]*.37) or h > q[4]*2.1:
                continue
            best = None
            for dt, prior in enumerate(reversed(stack[-2:]), 1):
                for prev in prior:
                    cost, _, last, _, vx, vy = prev
                    scale = (h+last[4])/2
                    dx, dy = (x-last[1])/dt/scale, (y-last[2])/dt/scale
                    speed = math.hypot(dx, dy)
                    change = abs(math.log(last[4]/h))
                    if speed > 1.1 or change > .56 or (dt > 1 and math.hypot(dx-vx, dy-vy) > .76):
                        continue
                    if min(last[1], 1280-last[1]) < scale*.7 and min(x, 1280-x) > min(last[1], 1280-last[1]):
                        continue
                    if (dt > 1 and (last[1] < scale or last[1] > 1280-scale)):
                        continue
                    value = (cost + 3.5*(dt-1) + 3*change + 1.5*speed
                             + 3*math.hypot(dx-vx, dy-vy) + (1-p)
                             + .055*abs(new[7]-last[7]) + .015*abs(new[5]-last[5])
                             + .15*abs(math.log(q[4]/h)) - 2*max(0, new[-1]-.32))
                    if best is None or value < best[0]:
                        best = (value, prev, new, j, dx, dy)
            if best:
                layer.append(best)
        if not layer and not any(stack[-1:]):
            break
        stack.append(layer)
    node = min(next(row for row in reversed(stack) if row), key=lambda r: r[0])
    trace = {}
    while node:
        _, node, q, t, _, _ = node
        trace[t] = q
    for t in sorted(trace, reverse=sign > 0):
        if (trace[t][0] >= .48 and trace[t][5] < 160) or t == i:
            break
        del trace[t]
    return trace


def _near(frames, start, stop):
    anchors = _anchors(frames, start, stop)
    if not anchors:
        return {}
    trace = anchors.copy()
    # Follow from the closer anchor in gaps. Never extrapolate across a cut.
    keys = sorted(anchors)
    for a, b in zip([None]+keys, keys+[None]):
        if a is not None and a+1 == b:
            continue
        middle = (a+b)//2 if a is not None and b is not None else None
        if a is not None:
            trace.update(_walk(frames, (a, anchors[a]), min(
                stop-1, a+90, middle if middle is not None else stop-1)))
        if b is not None:
            trace.update(_walk(frames, (b, anchors[b]), max(
                start, b-90, middle+1 if middle is not None else start)))
    return trace


def _distant(frames, start, stop, profile):
    """Keep sustained small tracks, ranked by the anchored head/shoulder profile.
    Similar clothes alone cannot enter a track. A weak margin means abstain.
    """
    proposals = []
    for path in _tracks(enumerate(frames[start:stop], start)):
        if len(path) < 20 or len(path) < .43*(path[-1][0]-path[0][0]+1):
            continue
        q = np.median([v for _, v in path], axis=0)
        error = (abs(q[5]-profile[5])/24 + abs(q[7]-profile[7])/9
                 + abs(q[8]-profile[8])/32)
        if error < 1.7 and q[10] > .6:
            proposals.append((error, path))
    result = []
    for error, path in proposals:
        if error > 1.20:
            continue
        if any(other is not path and score < error+.25 and
               other[-1][0] >= path[0][0] and other[0][0] <= path[-1][0]
               for score, other in proposals):
            continue
        result.append(path)
    return result


def _others(shots, pid, a, b):
    counts = defaultdict(int)
    for shot in shots:
        if a >= shot["end"] or b <= shot["start"]:
            continue
        for key, times in shot.get("observed", {}).items():
            direct = set(times)
            for t, _, _, _, h in shot.get("tracks", {}).get(key, ()):
                if t in direct and a <= t+shot["start"] < b and (key == pid or h >= .055):
                    counts[key] += 1
    if counts[pid]:
        return set()
    return {key for key, count in counts.items() if count >= 4}


def _away(shots, pid, cuts, spans, frames):
    """Require recurring alternative faces across multiple intervening cuts.
    No absence on the strength of a failed detection, or beyond the last anchor.
    """
    from .mask_links import _conflicts
    rivals = _conflicts(shots, {pid}).get(pid, set())
    anchored = [i for i, (start, stop, near, _) in enumerate(spans) if near]
    if len(anchored) < 2:
        return set()
    groups = {}
    for i in range(min(anchored)+1, max(anchored)):
        start, stop, near, far = spans[i]
        if (near or far or stop-start < 20
                or any(q[-1] >= .5 for row in frames[start:stop] for q in row)):
            continue
        groups[i] = _others(shots, pid, cuts[i], cuts[i+1])
    result = set()
    for i, other in groups.items():
        shared = set().union(*(other & groups.get(j, set()) for j in (i-1, i+1)))
        if len(shared) >= 2 and shared & rivals:
            result.add(i)
    return result


def _spans(frames, cuts):
    ticks = [math.ceil(t*10-1e-5) for t in cuts]
    anchors = [q for row in frames for q in row if q[-1] >= .48]
    if len(anchors) < 12:
        return []
    profile = np.median(anchors, axis=0)
    if profile[10] < .55:
        return []
    spans = []
    for start, stop in zip(ticks, ticks[1:]):
        near = _near(frames, start, stop)
        far = _distant(frames, start, stop, profile)
        spans.append((start, stop, near, far))
    return spans


def _box(q, far=False, typical=0):
    _, x, y, w, h = q[:5]
    if far:
        # Include narrow detections, tracking error and the visible chin.
        dx, dy = max(16, w, h), max(15, h)
    else:
        # At crossings the detector can briefly see only the crown. Use
        # both sides of the dip so a disappearing jaw stays protected.
        if h < .8*typical:
            y += .17*(typical-h)
            h = typical
        dx, dy = .65*max(w, .87*h), .68*h
        y += .12*h
    left, top = max(0., x-dx), max(0., y-dy)
    right, bottom = min(1280., x+dx), min(720., y+dy)
    return [left/1280, top/720, (right-left)/1280, (bottom-top)/720]


def _piece(path, a, b, far=False):
    rows = []
    for k, (tick, q) in enumerate(path):
        scale = 0.
        if not far:
            left = max(v[4] for _, v in path[max(0, k-5):k+1])
            right = max(v[4] for _, v in path[k:k+6])
            scale = min(left, right)
        rows.append([tick/10, *_box(q, far, scale)])
    return max(a, path[0][0]/10-.16), min(b, path[-1][0]/10+.16), rows


def _edge(frames, path, stop):
    # When the camera tilts down, a head leaving at the top can briefly
    # graze the boundary again. Protect that strip until the compatible
    # fragment comes back in. Never continue across an edit.
    tick, head = path[-1]
    if head[2] > 1.5*head[4]:
        return []
    after = min(stop, tick+41)
    choices = []
    for fragment in _tracks(enumerate(frames[tick+1:after], tick+1)):
        i, q = fragment[0]
        if (len(fragment) >= 4 and q[2] < 1.4*q[4]
                and abs(q[1]-head[1]) < (i-tick)*head[4]
                and abs(math.log(q[4]/head[4])) < .33):
            choices.append(fragment)
    if not choices:
        return []
    following = min(choices, key=lambda p: abs(p[0][1][1]-head[1]))
    # Only expand along the direction of the camera pan. A static band
    # across both endpoints also obscures neighbours at the starting edge.
    band = []
    for stamp, box in ((tick, head), following[0]):
        left = max(0., box[1]-4*head[4])
        width = min(1280., box[1]+4*head[4])-left
        band.append([stamp/10, left/1280, 0., width/1280, 2*head[4]/720])
    return [(tick/10, following[0][0]/10, band),
            _piece(following, following[0][0]/10, after/10, True)]


def _pieces(shots, pid, frames, cuts, source):
    spans = _spans(frames, cuts)
    away = _away(shots, pid, cuts, spans, frames)
    if not away:
        return []
    pieces = []
    for j, (start, stop, near, far) in enumerate(spans):
        a, b = cuts[j:j+2]
        if j in away:
            pieces.append((a, b, None))
            continue
        if not near and not far:
            # Unknown camera. Keep the safety mask rather than guess a new ID.
            pieces.append((a, b, [[a, 0., 0., 1., 1.]]))
            continue
        group = []
        for i in sorted(near):
            if group and i-group[-1][0] > 3:
                pieces.append(_piece(group, a, b))
                group = []
            group.append((i, near[i]))
        if group:
            pieces.append(_piece(group, a, b))
        for path in far:
            expanded = return_flow.extend(source, path, start, stop)
            pieces.append(_piece(expanded, a, b, True))
            pieces.extend(_edge(frames, expanded, stop))
    return pieces


def _clip(a, b, path, shot):
    """Keep unrelated trajectories separate, even within a single editor shot."""
    start, end = shot["start"], shot["end"]
    lo, hi = max(a, start), min(b, end)
    if hi-lo < 1e-6:
        return
    t = [lo] + [q[0] for q in path if lo+1e-6 < q[0] < hi-1e-6] + [hi]
    stamps, *coords = np.asarray(path).T
    boxes = np.column_stack([np.asarray(t)-start, *(np.interp(t, stamps, col) for col in coords)])
    gaps = []
    resumed = []
    if lo > start+1e-6:
        gaps.append([0., round(lo-start, 6)])
        resumed.append(gaps[0][1])
    if hi < end-1e-6:
        gaps.append([round(hi-start, 6), round(end-start, 6)])
    return dict(path=boxes.round(6).tolist(), absent=gaps, resumed=resumed)


def _split(shots, pid, pieces):
    if not pieces:
        return {}
    result = {}
    for s in shots:
        rows = [row for a, b, path in pieces if path and (row := _clip(a, b, path, s))]
        # Any direct sighting outside the proposed geometry vetoes the change
        # for that shot. Existing detections and review data stay intact.
        direct = set(s.get("observed", {}).get(pid, []))
        if any(not _covered(rows, t, x+w/2, y+h/2)
               for t, x, y, w, h in s.get("tracks", {}).get(pid, ()) if t in direct):
            continue
        if not rows:
            # A missing or truncated path must never clear a whole shot.
            away = sum(max(0., min(b, s["end"])-max(a, s["start"]))
                       for a, b, path in pieces if path is None)
            if away < s["end"]-s["start"]-1e-6:
                continue
            rows = [{"away": True}]
        result[s["id"]] = rows
    return result


def _covered(rows, t, x, y):
    for row in rows:
        if any(a <= t < b for a, b in row["absent"]):
            continue
        times, *coords = np.asarray(row["path"]).T
        u, v, w, h = (np.interp(t, times, c) for c in coords)
        if u <= x <= u+w and v <= y <= v+h:
            return True
    return False


def prepare(doc, folder, progress):
    """Optional import pass for one short, multi-cut foreground performance."""
    if len(doc["videos"]) != 1:
        return
    video, shots = doc["videos"][0], doc["shots"]
    if (video.get("role") != "main" or not 0 < video["duration"] <= 120
            or video.get("height", 0) < 720 or video.get("width", 0)*9 != video["height"]*16):
        return
    people = return_evidence.candidates(doc, shots)
    if not people:
        return
    folder = folder.resolve()
    progress(.999, "核对离场、遮挡和重新入画")
    try:
        observed = return_evidence.collect(video, people, folder)
        if not observed:
            return
        cuts, groups = observed
        for pid, frames in groups.items():
            pieces = _pieces(shots, pid, frames, cuts, folder/video["source"])
            saved = _split(shots, pid, pieces)
            for s in shots:
                if s["id"] in saved:
                    s.setdefault("return_masks", {})[pid] = saved[s["id"]]
    except (ImportError, OSError, ValueError, RuntimeError, cv2.error):
        return
