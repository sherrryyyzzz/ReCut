"""Editorial hints among already admitted shots. No identity or safety decisions."""
from __future__ import annotations

from math import ceil, isfinite
from statistics import median

import cv2
import numpy as np


class MouthActivity:
    """Short-lived aligned face patches. Measure local motion, not words or voice ID."""
    def __init__(self):
        self.previous = {}
        self.next = -1.
        self.pairs = self.active = self.samples = 0

    @staticmethod
    def _change(old, new):
        # Register the upper face first. Reject turns, scale jumps and blur.
        fixed = old[4:22, 4:36]
        if fixed.std() < 8:
            return None
        m = cv2.matchTemplate(new[:26], fixed, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (x, y) = cv2.minMaxLoc(m)
        if peak < .83:
            return None
        diff = new[y:y+32, x:x+32].astype(np.int16) - old[4:36, 4:36]
        residual = np.abs(diff - np.median(diff[:18]))
        base = float(residual[:18].mean())
        if base > 14:
            return None
        lips = residual[21:31, 7:25]
        return bool(lips.mean() > max(6., 1.3*base+1.5) and (lips > 12).mean() > .14)

    def add(self, frame, now, faces, internal_cut=False):
        if internal_cut:
            self.previous.clear()
        if now + 1e-6 < self.next:
            return
        self.next = now + .12
        self.samples += 1
        last, self.previous = self.previous, {}
        # No speaker attribution in group frames. Retain only one 40x40 patch.
        if len(faces) != 1:
            return
        pid, (x, y, w, h) = next(iter(faces.items()))
        height, width = frame.shape[:2]
        if min(x, y, 1-x-w, 1-y-h) < .008 or w*width < 36 or h*height < 48:
            return
        region = frame[round(y*height):round((y+h)*height), round(x*width):round((x+w)*width)]
        small = cv2.resize(region, (40, 40), interpolation=cv2.INTER_AREA)
        patch = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.previous[pid] = (now, patch)
        if pid not in last or not .08 <= now-last[pid][0] <= .24:
            return
        active = self._change(last[pid][1], patch)
        if active is not None:
            self.pairs += 1
            self.active += int(active)

    def result(self):
        if self.pairs < 12 or self.pairs < .50 * self.samples:
            return None
        return dict(pairs=self.pairs, active=round(self.active/self.pairs, 3))


def _movement(points, body):
    """Strongest sustained displacement within one continuous track.

    Use the top edge of a torso box (often cut off below the desk), or the
    centre of a face. Compare medians so an isolated detector jump cannot win.
    """
    best = (0., '', 0.)
    start = 0
    centres = []

    def pos(k):
        return median(z[0] for z in centres[k:k+3]), median(z[1] for z in centres[k:k+3])

    for i, (t, x, y, w, h) in enumerate(points):
        if i and (t - points[i-1][0] > .38 or t <= points[i-1][0]):
            start = i
        centres.append((x+w/2, y if body else y+h/2))
        if i-start < 5:
            continue
        # One to two seconds of context. Do not bridge a lost track.
        j = max(start, i-14)
        while j < i-4 and t - points[j][0] > 1.8:
            j += 1
        if i-j < 5 or t-points[j][0] < .45:
            continue
        x1, y1 = pos(j)
        x2, y2 = pos(i-2)
        dx, dy = abs(x2-x1), y2-y1
        strength = max(dx/.23, abs(dy)/.15)
        kind = ('up' if dy < 0 else 'down') if abs(dy)/.15 >= dx/.23 else 'across'
        if strength > best[0]:
            best = strength, kind, (t+points[j][0])/2
    return best


def signal(shot):
    """Return JSON-safe composition evidence before body assignment rewrites tracks."""
    view, stats = shot.get('view'), shot.get('tracking')
    duration = shot.get('end', 0) - shot.get('start', 0)
    if (not view or not stats or not isfinite(duration) or duration < .65
            or stats.get('frames', 0) < 10 or 'direct' not in stats):
        return None
    # Count simultaneous people over time, not the number of fragmented IDs.
    n = min(128, ceil(duration * 4))
    bins = [set() for _ in range(n)]
    clear, full = set(), set()
    motions = [(0., '', 0.)]
    def bucket(t):
        return max(0, min(n-1, int(t*n/duration)))
    for pid, rows in shot.get('tracks', {}).items():
        observed = set(shot.get('observed', {}).get(pid, []))
        if len(observed) < 3:
            continue
        points = [p for p in rows if p[0] in observed and min(p[3:]) >= .025]
        if len(points) < 3:
            continue
        for t, x, y, w, h in points:
            i = bucket(t)
            bins[i].add(pid)
            if min(x, y, 1-x-w, 1-y-h) >= .009:
                clear.add(i)
        motions.append(_movement(points, False))
    for track in shot.get('bodies', []):
        path = track.get('path', {})
        points = path.get('points', [])
        if len(points) < 4 or len(path.get('observed', [])) < 2:
            continue
        full.update(bucket(p[0]) for p in points)
        motions.append(_movement(points, True))
    seen = sum(bool(v) for v in bins)
    # A missing face alone is never evidence of an empty shot. Both detectors
    # must have run for long enough, without a single supported observation.
    empty = (duration >= 1.25 and stats['frames'] >= 24 and stats['direct'] == 0
             and stats.get('body_direct') == 0 and not shot.get('tracks')
             and not shot.get('bodies') and not shot.get('people')
             and not view.get('face') and view.get('usable', 0) >= 50)
    if not empty and max(seen, len(full)) < max(2, .18*n):
        return None
    strength, direction, when = max(motions)
    stable = not view.get('cuts') and view.get('stability', 100) >= 70
    action = direction if stable and strength >= 1. else ''
    activity = view.get('mouth') or {}
    mouth = None
    # Require several independent changes to count as an active mouth.
    if (stable and activity.get('pairs', 0) >= 12 and len(clear)/n >= .65
            and 0 <= activity.get('active', -1) <= 1
            and (activity['active'] <= .08 or round(activity['pairs']*activity['active']) >= 4)):
        mouth = activity['active']
    return dict(coverage=round(seen/n, 3), clipped=round((seen-len(clear))/max(1,seen), 3),
                group=round(sum(len(v) >= 2 for v in bins)/n, 3), body=round(len(full)/n, 3),
                empty=empty, action=action, phase=round(when/duration, 3) if action else None,
                reaction=bool(stable and .14 <= strength < 1. and len(clear)/n >= .6),
                mouth=mouth)


def explain(main, candidate):
    """Describe a bounded preference. Only precomputed shots participate."""
    a, b = main.get('reaction'), candidate.get('reaction')
    parts = []
    def add(points, reason):
        parts.append((points, reason))
    if not a or not b or a['empty']:
        return dict(delta=0, reasons=[])
    if b['empty']:
        add(-16, '人脸与全身检测均未见人物')
    else:
        if b['coverage'] >= .2 and b['clipped'] >= .35:
            add(-round(13*b['clipped']), '人脸频繁贴边，构图可能不完整')
        elif b['coverage'] >= .72 and b['clipped'] <= .08:
            add(2, '人脸持续可见')
        elif a['coverage'] >= .6 and b['coverage'] < .35:
            add(-3, '人物面部可见时间短')
        if a['group'] >= .4 and b['group'] >= .4:
            add(2, '保留多人互动构图')
        if a['action']:
            if a['action'] == b['action'] and abs(a['phase']-b['phase']) <= .26:
                add(6, '人物移动趋势与时段接近')
            elif max(b['body'], b['coverage']) >= .60:
                add(-5, '未见相似的同期动作')
        elif b['reaction'] and b['clipped'] < .2:
            add(1, '人物有轻微动作')
        # Only reward mouth evidence in a corroborated synchronous window.
        # Lower-face motion alone cannot identify a speaker.
        if (main.get('id') and candidate.get('paired') == main['id']
                and candidate.get('sync', {}).get('score', 0) >= 75
                and a['mouth'] is not None and a['mouth'] >= .18
                and b['mouth'] is not None and b['clipped'] < .1):
            source = set(main.get('people', []))
            other = set(candidate.get('people', []))
            if (len(source) == 1 and source == other and b['mouth'] >= .18
                    and abs(a['mouth']-b['mouth']) < .20):
                add(1, '同期同一人物的口部活动程度接近')
            elif source and other and source.isdisjoint(other) and b['mouth'] <= .08 and b['reaction']:
                add(1, '同期可见安静的反应镜头')
    return dict(delta=max(-18, min(8, sum(n for n, _ in parts))),
                reasons=[s for _, s in parts])


def bonus(main, candidate):
    return explain(main, candidate)['delta']
