"""Plan shot-relative pixelation from local detector evidence.

Face paths are taken from the immutable observations, never from the crop
planner's (often much wider) body boxes. An estimated location does not
reassign an identity. Both preview and export use the same padded keyframes.
"""
from bisect import bisect_left
from collections import defaultdict
from math import isfinite
import hashlib
import json
import re

import cv2
import numpy as np

from algorithms.detection.return_views import _anchors, _near, _same_view, _tiles
from algorithms.optimization import mask_presence, mask_conflict, mask_recovery

FILTERS = {"pixel","coarse","blur","black"}
STICKERS = {"smile","kitten"}


def _validate_offsets(offsets, main_ids):
    if not isinstance(offsets, dict) or not set(offsets) <= main_ids:
        raise ValueError("调整打码位置时请选择有效镜头")
    for tracks in offsets.values():
        if not isinstance(tracks, dict) or len(tracks) > 64:
            raise ValueError("每个镜头最多可调整 64 条打码轨迹")
        for key, points in tracks.items():
            if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{16}", key):
                raise ValueError("打码轨迹编号无效")
            if not isinstance(points, list) or len(points) > 128:
                raise ValueError("每条打码轨迹最多可设置 128 个位置关键帧")
            previous = -1
            for row in points:
                if (not isinstance(row, list) or len(row) != 3 or
                        not all(type(v) is int or (type(v) is float and isfinite(v)) for v in row)):
                    raise ValueError("打码位置关键帧需要时间、水平和竖直偏移量")
                t, dx, dy = row
                if not (0 <= t and previous < t and -1 <= dx <= 1 and -1 <= dy <= 1):
                    raise ValueError("打码偏移量应在 -1 到 1 之间，关键帧时间须非负且严格递增")
                previous = t


def validate_styles(styles, selected, main_ids):
    if not isinstance(styles,dict) or not set(styles).issubset(selected):
        raise ValueError("请先为该人物开启自动打码")
    for spec in styles.values():
        if not isinstance(spec,dict) or set(spec)-{"style","size","strength","sizes","offsets","retracks"}:
            raise ValueError("马赛克参数无效")
        _validate_offsets(spec.get("offsets", {}), main_ids)
        _validate_retracks(spec.get("retracks", {}), main_ids)
        name = spec.get("style","pixel")
        if not isinstance(name,str) or (name not in FILTERS|STICKERS
                                         and not re.fullmatch("image:[0-9a-f]{32}",name)):
            raise ValueError("未知的马赛克样式")
        sizes = spec.get("sizes",{})
        if not isinstance(sizes,dict) or not set(sizes)<=main_ids:
            raise ValueError("单独调整大小时请选择有效镜头")
        if any(type(n) is not int or not 75<=n<=180 for n in [spec.get("size",100), *sizes.values()]):
            raise ValueError("马赛克范围应为 75% 到 180%")
        strength = spec.get("strength",100)
        if type(strength) is not int or not 60<=strength<=200:
            raise ValueError("马赛克颗粒大小应为 60% 到 200%")


def resize_path(path, percent):
    """Scale around each tracking center. A whole-frame safety mask stays whole."""
    if percent==100:
        return path
    delta=(percent-100)/200
    result = []
    for row in path:
        t,x,y,w,h = row
        if w == h == 1:
            result.append(row)
        else:
            result.append(_key(t, x-delta*w, y-delta*h, x+(1+delta)*w, y+(1+delta)*h))
    return result


def path_key(path):
    """Anchor corrections to the original, unscaled observations, not their order."""
    raw = json.dumps(path, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _offsets_for(spec, shot, key):
    # An obsolete key refers to another set of observations. Do not apply
    # its positions or time-check them against a new trajectory.
    points = spec.get("offsets", {}).get(shot["id"], {}).get(key, [])
    if points and points[-1][0] > shot["end"]-shot["start"] + 1e-9:
        raise ValueError("打码位置关键帧时间超出镜头范围")
    return points


def _bracket(rows, t):
    """Hold endpoints. At an actual key the neighboring gap is irrelevant."""
    i = bisect_left(rows, t, key=lambda row: row[0])
    if i == len(rows):
        return rows[-1], rows[-1]
    if not i or t == rows[i][0]:
        return rows[i], rows[i]
    return rows[i-1], rows[i]


def _interpolate(t, a, b):
    if a[0] == b[0]:
        return a[1:]
    weight = (t-a[0])/(b[0]-a[0])
    return [u+(v-u)*weight for u,v in zip(a[1:], b[1:])]


def offset_path(path, points):
    """Add shot-relative movement to a resized path, without shrinking the mask."""
    if not points:
        return path
    # The export clock resolves microseconds. Keep the last correction at
    # each tick and never create duplicate keys in the rendered trajectory.
    offsets = {round(t, 6): [round(t, 6), dx, dy] for t, dx, dy in points}
    corrections = list(offsets.values())
    original = {row[0]: row for row in path}
    result = []
    for t in sorted(original.keys() | offsets.keys()):
        a, b = _bracket(path, t)
        if a[3] == a[4] == 1 or b[3] == b[4] == 1:
            # Whole-frame safety keys and their transitions are immutable.
            if t in original:
                result.append(original[t])
            continue
        x, y, w, h = _interpolate(t, a, b)
        dx, dy = _interpolate(t, *_bracket(corrections, t))
        x = max(0., min(x+dx, 1.-w))
        y = max(0., min(y+dy, 1.-h))
        result.append([round(float(v), 6) for v in (t, x, y, w, h)])
    return result


def _validate_retracks(retracks, main_ids):
    if not isinstance(retracks, dict) or not set(retracks) <= main_ids:
        raise ValueError("请选择可重新框选的镜头")

    def number(v):
        return type(v) in (float, int) and abs(v) <= 1e9 and isfinite(v)

    for sid, tracks in retracks.items():
        if not isinstance(tracks, dict) or len(tracks) > 64:
            raise ValueError("重新跟踪的轨迹数量无效")
        for key, segments in tracks.items():
            if (not isinstance(key, str) or not re.fullmatch("[0-9a-f]{16}", key)
                    or not isinstance(segments, list) or not 1 <= len(segments) <= 32):
                raise ValueError("每个遮挡框可保留 32 次重新框选")
            previous = -1
            for segment in segments:
                if (not isinstance(segment, dict)
                        or set(segment) - {"start", "path", "lost", "size", "points", "absent", "resumed"}):
                    raise ValueError("重新跟踪参数无效")
                start, path, lost = (segment.get(k) for k in ("start", "path", "lost"))
                size, points = segment.get("size", 100), segment.get("points", [])
                if not number(start) or start < 0 or start != round(start, 6) or start <= previous:
                    raise ValueError("重新框选时间必须递增")
                previous = round(start, 6)
                if type(size) is not int or not 75 <= size <= 180:
                    raise ValueError("重新框选后的大小无效")
                if not isinstance(path, list) or not 1 <= len(path) <= 30000:
                    raise ValueError("重新跟踪需要一条有效的轨迹")
                last = -1
                if lost is not None and (not number(lost) or lost != round(lost, 6) or lost <= start):
                    raise ValueError("跟踪中断时间无效")
                for row in path:
                    if (not isinstance(row, list) or len(row) != 5 or not all(map(number, row))
                            or row[0] != round(row[0], 6) or row[0] <= last or min(row[1:3]) < 0
                            or min(row[3:]) <= .00001 or max(row[3:]) > 1 or row[1]+row[3] > 1.000001
                            or row[2]+row[4] > 1.000001):
                        raise ValueError("重新跟踪的时间或遮挡范围无效")
                    last = round(row[0], 6)
                    if lost is not None and row[0] >= lost and row[1:] != [0., 0., 1., 1.]:
                        raise ValueError("跟踪中断后需要全画面保护")
                if path[0][0] != start or (lost is not None and not any(r[0] == lost for r in path)):
                    raise ValueError("重新跟踪的起始或中断帧无效")
                ranges, returns = segment.get("absent", []), segment.get("resumed", [])
                if not all(isinstance(rows,list) and len(rows)<=30000 for rows in (ranges,returns)):
                    raise ValueError("出入画时段无效")
                last = start
                for interval in ranges:
                    if (not isinstance(interval,list) or len(interval)!=2 or
                            not all(number(t) and round(t,6)==t for t in interval)
                            or not last < interval[0] < interval[1]
                            or (lost is not None and interval[1] > lost)):
                        raise ValueError("离场时段必须按顺序排列，不能覆盖框选帧或中断保护")
                    last = interval[1]
                last = start
                for t in returns:
                    if (not number(t) or round(t,6)!=t or t<=last
                            or (lost is not None and t>=lost)):
                        raise ValueError("重新入画时间无效")
                    last = t
                _validate_offsets({sid: {key: points}}, main_ids)
                if points and (points[0][0] < start or (lost is not None and points[-1][0] >= lost)):
                    raise ValueError("修正点不在重新跟踪的有效范围内")


def _replace_suffix(path, new_path):
    """Use a discrete switch. The old spline keeps all its earlier values."""
    start = new_path[0][0]
    if start <= 0:
        return new_path
    before = round(start - .000001, 6)
    prefix = path[:bisect_left(path, before, key=lambda row: row[0])]
    prefix.append([before, *_interpolate(before, *_bracket(path, before))])
    return prefix + new_path


def _retrack_shot(state, shot, choice):
    """Compose each manually seeded track over an independent, intact base."""
    sid = shot["id"]
    duration = round(shot["end"]-shot["start"], 6)
    styles = state.get("mosaic_styles", {})
    groups = [styles.get(owner, {}).get("retracks", {}).get(sid, {}).get(key, [])
              for owner, key in zip(choice["mosaic_owners"], choice["mosaic_keys"])]
    if not any(groups):
        return
    if choice["mosaic_full"] and len(choice["mosaic_people"]) > 1:
        # A single selection cannot substitute for several unlocated people.
        return
    paths = choice["mosaic"]
    widths = [min(1., max((r[1]+r[3])-r[1] for r in path)) for path in paths]
    profiles = [[[0., max(widths)]] for _ in paths]
    absent = choice.get("mosaic_absent", [[] for _ in paths])
    resumed = choice.get("mosaic_resumed", [[] for _ in paths])
    for i, segments in enumerate(groups):
        for segment in segments:
            start, rows = segment["start"], segment["path"]
            points = segment.get("points", [])
            gaps, returns = segment.get("absent", []), segment.get("resumed", [])
            if (start >= duration or rows[-1][0] > duration
                    or (gaps and gaps[-1][1] > duration)
                    or (returns and returns[-1] >= duration)
                    or (points and points[-1][0] > duration)):
                raise ValueError("重新框选时间超出当前镜头")
            # A new selection always wins at its first frame, even inside
            # a previously hidden interval. No stale return may override it.
            absent[i] = [[a,min(b,start)] for a,b in absent[i] if a<start] + gaps
            resumed[i] = [t for t in resumed[i] if t<start] + returns
            size = segment.get("size", 100)
            tail = offset_path(resize_path(rows, size), points)
            paths[i] = _replace_suffix(paths[i], tail)
            # Never let a larger replacement change the pixelation grid on
            # the already-corrected prefix or on another person's mask.
            width = max((r[3] for r in tail if r[3:] != [1.,1.]),default=1.)
            profiles[i] = [p for p in profiles[i] if p[0] < start] + [[start, width]]
            for row in tail:
                value = 1. if row[3:]==[1.,1.] else width
                if profiles[i][-1][1]!=value:
                    if row[0]==start:
                        profiles[i].pop()
                    profiles[i].append([row[0],value])
            choice["mosaic_reduced"] |= size < 100
            choice["mosaic_adjusted"] |= any(x or y for _, x, y in points)
    partial = any(r[3:] == [1., 1.] for path in paths for r in path)
    choice.update(mosaic_widths=profiles, mosaic_base_widths=widths,
                  mosaic_retracked=True, mosaic_review=True,
                  mosaic_partial=partial, mosaic_full=False)
    _presence(choice, absent, resumed)


def _presence(choice, absent, resumed):
    for name, rows in (("mosaic_absent", absent), ("mosaic_resumed", resumed)):
        if any(rows):
            choice[name] = rows
            choice["mosaic_review"] = True
        else:
            choice.pop(name, None)


def targets(shot, blocked):
    """Return every actual or possible restriction on this shot."""
    result = blocked.intersection(shot["people"])
    result.update(blocked.intersection(shot.get("mask_links", {})))
    result.update(shot.get("guard_ids", ()))
    for ids in shot.get("hold_ids", {}).values():
        result.update(ids)
    return result


def editable(shot):
    return shot["role"] == "main" or (shot["role"] == "alt" and
            (any(shot.get("tracks", {}).values()) or bool(shot.get("bodies"))))


def _key(t, left, top, right, bottom):
    x, y = max(0., left), max(0., top)
    w, h = min(1., right)-x, min(1., bottom)-y
    return [round(float(v), 6) for v in (t, x, y, w, h)]


def _pad(row, body=False, head_height=None):
    t, x, y, w, h = row
    if body:
        if head_height:
            # A known seated face scale helps avoid ballooning the mask onto
            # the whole torso when someone bends over or raises their arms.
            half = min(.58*w, max(.33*w, .79*head_height))
            return _key(t, x+w/2-half, y-.06*h, x+w/2+half, y+min(.61*h,2.05*head_height))
        # A body track may be seated or partially clipped. Cover shoulders
        # as well as the head, including a margin above the detector box.
        return _key(t, x-.08*w, y-.1*h, x+1.08*w, y+.61*h)
    return _key(t, x-.36*w, y-.53*h, x+1.36*w, y+1.22*h)


def _envelope(t, rows):
    return _key(t, min(r[1] for r in rows), min(r[2] for r in rows),
                max(r[1]+r[3] for r in rows), max(r[2]+r[4] for r in rows))


def _valid(rows, length):
    return all(len(r)==5 and all(isfinite(v) for v in r)
               and 0<=r[0]<=length+.00001 and min(r[1:3])>=0
               and min(r[3:])>.00001 and r[1]+r[3]<=1.00001
               and r[2]+r[4]<=1.00001 for r in rows)


def _nearest(rows, times, t):
    i = bisect_left(times, t)
    return min(rows[max(0,i-1):i+1], key=lambda r:abs(r[0]-t))


def _follow(faces, bodies, length, *, annotated=False, head_height=None, allow_partial=False):
    """Prefer face detail, fill interruptions with supported body positions."""
    faces, bodies = sorted(faces), sorted(bodies)
    if not _valid(faces, length) or not _valid(bodies, length):
        return None, True
    marks = defaultdict(list)
    for row in faces:
        marks[row[0]].append(_pad(row))
    ft = [r[0] for r in faces]
    estimated = not faces
    for row in bodies:
        if faces and abs(_nearest(faces, ft, row[0])[0]-row[0]) < .17:
            continue
        estimated = True
        marks[row[0]].append(_pad(row, body=True, head_height=head_height))
    if not marks:
        return None, True
    rows = [_envelope(t, marks[t]) for t in sorted(marks)]
    limit = .62 if annotated else .36
    gaps = [(a[0],b[0]) for a,b in zip(rows,rows[1:]) if b[0]-a[0]>limit]
    if rows[0][0]>limit:
        gaps.insert(0,(None,rows[0][0]))
    if length-rows[-1][0]>limit:
        gaps.append((rows[-1][0],None))
    if gaps:
        tracked = sum(b[0]-a[0] for a,b in zip(rows,rows[1:]) if b[0]-a[0]<=limit)
        if not allow_partial or tracked<.45:
            return None, True
        estimated = True
    # A small temporal envelope damps jitter and includes fast movement on
    # either side of a detector update, without shrinking any observation.
    keys = [_envelope(r[0], [p for p in rows[max(0,i-2):i+3] if abs(p[0]-r[0])<=.14])
            for i,r in enumerate(rows)]
    # Keep supported parts of a direct track visible. Never interpolate across
    # a long outage or carry one location all the way through an entrance.
    for a,b in gaps:
        for t in (0. if a is None else a+.035, length if b is None else b-.035):
            keys.append([round(t,6),0.,0.,1.,1.])
    keys.sort()
    return keys, estimated


def _body_rows(shot, pid):
    return [row for b in shot.get("bodies", ()) if b["owner"]==pid
            for row in b["path"]["points"]]


def _possible(shot, pid):
    return [owner for owner, ids in shot.get("hold_ids", {}).items() if pid in ids]


def _stationary_region(rows, length):
    # Only use a short, stationary seat observation as a *review* region.
    # A moving or single, fleeting detection cannot constrain a whole shot.
    if (len(rows)<3 or not _valid(rows, length) or rows[-1][0]-rows[0][0]<.4
            or np.ptp([x+w/2 for _,x,y,w,h in rows])>.055
            or np.ptp([y for _,x,y,w,h in rows])>.09):
        return None
    return [_envelope(0., [_key(t,x,y-.04*h,x+w,y+.5*h) for t,x,y,w,h in rows])]


class _Views:
    """Find evidence only within another appearance of the same camera."""
    def __init__(self, raw, shots, folder):
        self.raw = raw
        self.folder = folder.resolve()
        self.tiles = {}
        self.files = {}
        self.groups = []
        self.manual = set()
        self.blocked = set()
        self.conflicts = {}
        self.references = defaultdict(list)
        for s in shots:
            for pid in set(s["people"]) | {p for values in s.get("hold_ids",{}).values() for p in values}:
                self.references[pid].append(s)

    def _image(self, shot):
        key = shot["id"]
        if key not in self.tiles:
            self.tiles[key] = None
            if shot.get("thumb") and not shot.get("view",{}).get("cuts"):
                path = (self.folder/shot["thumb"]).resolve()
                if path.is_relative_to(self.folder) and path.is_file():
                    image = cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_COLOR)
                    if image is not None:
                        self.tiles[key] = _tiles(image)
        return self.tiles[key]

    def same(self, shot, other):
        a,b = self._image(shot),self._image(other)
        return a is not None and b is not None and _same_view(a,b)

    def similar(self, shot, pid):
        view = self._image(shot)
        if view is None:
            return
        for ref in self.references[pid]:
            if (ref is shot or ref.get("exclude") or abs(shot["start"]-ref["start"])>90):
                continue
            other = self._image(ref)
            if other is not None and _same_view(view, other):
                yield ref

    def return_path(self, shot, pid):
        raw = self.raw[shot["id"]]
        length = shot["end"]-shot["start"]
        faces = [r for points in raw.get("tracks",{}).values() for r in points]
        for ref in self.similar(shot, pid):
            anchor = _anchors(self.raw[ref["id"]]).get(pid)
            if anchor:
                x,y,h = anchor
                # Repeated single-person close-ups often split one face into
                # several IDs as the person lowers or turns their head.
                if shot.get("view",{}).get("simultaneous")==1 and any(
                        _near(anchor,(u+w/2,v+d/2,d)) for _,u,v,w,d in faces):
                    close = [r for r in faces if abs(r[1]+r[3]/2-x)<.85*h and .5*h<r[4]<1.7*h]
                    path,_ = _follow(close, [], length)
                    if path:
                        return path
                # In a wider view follow the occupied body nearest the seat.
                # Include only faces inside its upper portion at the same time.
                options = []
                for b in shot.get("bodies", ()):
                    rows = b["path"]["points"]
                    if b.get("manual") or len(rows)<3:
                        continue
                    hits = sum(u<=x<=u+w and v-.1*d<=y<=v+.6*d for _,u,v,w,d in rows)
                    if hits>=max(3, .15*len(rows)):
                        options.append((hits,rows))
                if options:
                    body = max(options, key=lambda pair:pair[0])[1]
                    bt = [r[0] for r in body]
                    inside = []
                    for r in faces:
                        t,u,v,w,d = _nearest(body,bt,r[0])
                        if (abs(t-r[0])<.18 and u<=r[1]+r[3]/2<=u+w
                                and v-.1*d<=r[2]+r[4]/2<=v+.48*d):
                            inside.append(r)
                    path,_ = _follow(inside,body,length,head_height=h)
                    if path:
                        return path
            if shot.get("distant_group"):
                # Another angle's identity is never copied. Reuse a tentative
                # seat only in this same view with a corroborating face here.
                for owner in _possible(ref,pid):
                    path = _stationary_region(_body_rows(ref,owner), ref["end"]-ref["start"])
                    if not path:
                        continue
                    _,x,y,w,h = path[0]
                    nearby = [_pad(r) for r in faces if x<=r[1]+r[3]/2<=x+w
                              and y+.2*h<=r[2]+r[4]/2<=y+h]
                    if nearby:
                        return [_envelope(0.,path+nearby)]
        return None

    def locate(self, shot, pid):
        raw = self.raw[shot["id"]]
        length = shot["end"]-shot["start"]
        if pid in shot["people"]:
            faces = raw.get("tracks",{}).get(pid,[])
            path, estimated = _follow(faces, _body_rows(shot,pid), length,
                                      annotated="tracking" not in raw, allow_partial=True)
            if path:
                return [path], estimated or bool(raw.get("incomplete",{}).get(pid))
            return [], True
        if pid in shot.get("guard_ids",()) and not shot.get("distant_group"):
            path = self.return_path(shot,pid)
            if path:
                return [path], True
        paths = []
        for owner in _possible(shot,pid):
            body = _body_rows(shot,owner)
            path,_ = _follow(raw.get("tracks",{}).get(owner,[]),body,length)
            path = path or _stationary_region(body,length)
            if not path:
                return [], True
            paths.append(path)
        if not paths and shot.get("distant_group"):
            path = self.return_path(shot,pid)
            if path:
                paths.append(path)
        return paths, True


def _camera_links(doc, shots, views, selected):
    """Link to this shot's own observations, without rewriting the cast."""
    if len(shots) < 2:
        return
    from algorithms.detection import mask_links

    state = doc["settings"]
    styles = doc.get("_mask_seed_styles", state.get("mosaic_styles", {}))
    blocked = set(state["blocked"])
    raw = views.raw
    by_id = {s["id"]:s for s in shots}
    order = {s["id"]:i for i,s in enumerate(shots) if s["role"] == "main"}
    pinned = {alt:sid for sid,alt in state["overrides"].items() if alt in by_id}

    def slot(s):
        sid = s["id"]
        return order.get(sid, order.get(pinned.get(sid, s.get("paired"))))

    def direct(s, pid):
        return (pid in s["people"] and (raw[s["id"]].get("tracks", {}).get(pid)
                or any(b["owner"] == pid and b["path"]["points"] for b in s.get("bodies", ()))))

    def eligible(s, pid, target):
        edit = state.get("edits", {}).get(s["id"], {})
        if ("people" in edit or pid in edit.get("cleared", ()) or target in blocked
                or pid in s["people"] or not direct(s, target)):
            return False
        # A body assigned to someone else or explicitly dismissed by the
        # editor is stronger evidence than automatic face similarity.
        for body in s.get("bodies", ()):
            if target in (body.get("person"), body.get("owner"), body.get("anchor")):
                if body.get("manual") or body["id"] in state.get("dismissed", {}):
                    return False
        return True

    matches = mask_links.match(doc, views.folder, selected)
    first, seeds = {}, {}
    for s in sorted(shots, key=lambda v: slot(v) if slot(v) is not None else len(shots)):
        sid, at = s["id"], slot(s)
        if s.get("exclude") or not editable(s):
            continue
        found = {}
        for pid in selected:
            if direct(s, pid):
                source = first.setdefault(pid, sid)
                if source != sid:
                    found[pid] = dict(target=pid, source=source, kind="same")
                continue
            hit = matches.get(sid, {}).get(pid)
            kind = "face"
            if pid in seeds and at is not None and at > seeds[pid][0]:
                newer = seeds[pid][1].get(sid, {}).get(pid)
                if newer:
                    hit, kind = newer, "selection"
            if not hit or not eligible(s, pid, hit["target"]):
                continue
            ref = by_id.get(hit["source"])
            # Excluding a clip from the cut does not negate its face evidence.
            if not ref or ref is s or (kind == "face" and not direct(ref, pid)):
                continue
            found[pid] = dict(hit, kind=kind)
        # A target shared by competing identities cannot be assigned either
        # style. Keep any pre-existing uncertainty guards in that case.
        claimed = [item["target"] for item in found.values()]
        for pid, item in found.items():
            if claimed.count(item["target"]) != 1:
                continue
            item["camera"] = by_id[item["source"]].get("video") != s.get("video")
            s.setdefault("mask_links", {})[pid] = item
            if item["target"] != pid:
                s["guard"] = True
                s["guard_ids"] = sorted(set(s.get("guard_ids", ())) | {pid})
                if set(s["guard_ids"]) <= s["mask_links"].keys():
                    s["guard_reason"] = "mask_link"

        # Explicit selections may supply a clearer angle for *later* cuts.
        # Never feed automatic matches back as references. Validate the
        # original observation key before reading a persisted correction.
        if at is None or sid in state["overrides"]:
            continue
        for pid in selected:
            edits = styles.get(pid, {}).get("retracks", {}).get(sid, {})
            if not edits or pid not in targets(s, blocked):
                continue
            paths, _ = _local_paths(views, s, pid, styles[pid])
            keys = {path_key(p) for p in paths or [[[0.,0.,0.,1.,1.]]]}
            rows = [parts[-1] for key,parts in edits.items() if key in keys and parts]
            if len(rows) != 1:
                continue
            t, *box = rows[0]["path"][0]
            if t >= s["end"] - s["start"] or box[2:] == [1., 1.]:
                continue
            seed = dict(id=sid, at=t, box=box)
            seeds[pid] = at, mask_links.match(doc, views.folder, [pid], seed=seed)


def _local_paths(views, s, pid, spec):
    paths,review = _original_paths(views,s,pid,spec)
    sid = s["id"]
    edits = set(spec.get("retracks", {}).get(sid, {})) | set(spec.get("offsets", {}).get(sid, {}))
    if edits.intersection(path_key(p) for p in paths or [[[0.,0.,0.,1.,1.]]]):
        return paths,review
    # The motion pass only proposes geometry for an existing restriction.
    # Keep the original plan for explicit decisions or multiple restrictions.
    motion = views.raw[sid].get("motion_masks", {}).get(pid)
    if (motion and s["role"] == "main" and sid not in views.manual
            and views.blocked == {pid} and len(paths or []) <= 1
            and not any(b.get("manual") for b in s.get("bodies", ()))):
        return [motion], True
    target = s.get("mask_links", {}).get(pid, {}).get("target",pid)
    try:
        recovered = mask_recovery.recover(views,s,pid,target,paths)
    except (cv2.error, OSError, RuntimeError, ValueError):
        recovered = None
    if recovered:
        return recovered,True
    return paths,review


def _original_paths(views, s, pid, spec):
    """Keep edits on their original base path, even after an index upgrade."""
    target = s.get("mask_links", {}).get(pid, {}).get("target", pid)
    paths, uncertain = views.locate(s, target)
    if target == pid:
        return paths, uncertain
    sid = s["id"]
    edited = set(spec.get("retracks", {}).get(sid, {})) | set(spec.get("offsets", {}).get(sid, {}))
    if edited.intersection(path_key(p) for p in paths):
        return paths, True
    # A single close-up may have several short IDs. Preserve a supported
    # continuous return track in preference to a fragment with large gaps.
    partial = not paths or any(row[3:] == [1., 1.] for p in paths for row in p)
    if edited or (partial and s.get("view", {}).get("simultaneous") == 1):
        old, _ = views.locate(s, pid)
        if edited.intersection(path_key(p) for p in old or [[[0.,0.,0.,1.,1.]]]):
            return old, True
        if old and partial and len(old) == 1:
            # A speculative seat elsewhere in the image must never replace
            # a positively recognized face, even in a one-person shot.
            times = [row[0] for row in old[0]]
            faces = views.raw[sid].get("tracks", {}).get(target, ())
            for t,x,y,w,h in faces:
                _,u,v,a,b = _nearest(old[0], times, t)
                if not (u<=x+w/2<=u+a and v<=y+h/2<=v+b):
                    break
            else:
                if faces:
                    return old, True
    return paths, True


def _return_paths(views, s, selected, refs):
    """Only accept the optional import pass for an unambiguous single owner."""
    sid = s["id"]
    if (len(selected) != 1 or views.blocked != set(selected)
            or s["role"] != "main" or sid in views.manual):
        return
    pid = selected[0]
    rows = views.raw[sid].get("return_masks", {}).get(pid)
    if not rows or s.get("mask_links", {}).get(pid, {}).get("target", pid) != pid:
        return
    spec = refs.get(pid, {})
    edits = set(spec.get("retracks", {}).get(sid, {})) | set(spec.get("offsets", {}).get(sid, {}))
    if rows == [{"away": True}]:
        # Only dismiss generic group and tentative body warnings for this
        # owner on the working copy. Never overrule a link or explicit edit.
        if (not edits and pid not in s["people"] and not s.get("mask_links")
                and not s.get("guard_reason") and not s.get("tracks", {}).get(pid)
                and (not s.get("guard") or s.get("guard_ids") == [pid])
                and (not s.get("hold") or (s.get("hold_ids")
                     and all(ids == [pid] for ids in s["hold_ids"].values())))):
            for name in ("guard", "guard_ids", "hold", "hold_ids"):
                s.pop(name, None)
            s["return_away"] = pid
        return
    if edits and not edits.issubset(path_key(row["path"]) for row in rows):
        return
    if pid not in targets(s, views.blocked):
        s["guard"] = True
        s["guard_ids"] = [pid]
    return rows


def prepare(doc, shots, folder):
    state = doc["settings"]
    selected = state.get("mosaic", [])
    blocked = set(state["blocked"])
    if (not isinstance(selected,list) or not all(isinstance(p,str) for p in selected)
            or len(set(selected))!=len(selected) or not set(selected)<=blocked):
        raise ValueError("打码对象必须是已受限的人物，且不能重复")
    styles=state.get("mosaic_styles",{})
    validate_styles(styles,selected,{s["id"] for s in shots if editable(s)})
    if not selected:
        return {}
    views = _Views({s["id"]:s for s in doc["shots"]}, shots, folder)
    from algorithms.detection import mask_links
    views.files = {v["id"]:mask_links._local(views.folder,v.get("proxy"),r"proxy/[A-Za-z0-9_-]+\.mp4")
                   for v in doc.get("videos",())}
    views.blocked = blocked
    views.conflicts = mask_links._conflicts(doc["shots"],set(selected))
    views.manual = {s["id"] for s in shots if s["id"] in state.get("edits",{})
                    or any(b.get("manual") or b["id"] in state.get("dismissed",{})
                           for b in s.get("bodies",()))}
    views.groups = [s for s in shots if s.get("distant_group") and s["role"]=="main"
                    and not s.get("exclude") and s["id"] not in views.manual]
    _camera_links(doc, shots, views, selected)
    mask_conflict.resolve(doc, shots, views.folder)
    refs = doc.get("_mask_seed_styles", styles)
    proxies = {v["id"]: views.folder/v["proxy"] for v in doc.get("videos",())
               if isinstance(v.get("proxy"),str) and re.fullmatch(r"proxy/[A-Za-z0-9_-]+\.mp4",v["proxy"])}
    result = {}
    for s in shots:
        if not editable(s) or s.get("exclude") or s["id"] in state["overrides"]:
            continue
        returns_plan = _return_paths(views, s, selected, refs)
        ids = targets(s, blocked)
        if not ids or not ids.issubset(selected):
            continue
        paths, owners, keys, absent, resumed = [], [], [], [], []
        review = full = partial = reduced = adjusted = False
        for pid in sorted(ids):
            actual = s.get("mask_links", {}).get(pid, {}).get("target", pid)
            if returns_plan:
                masks, uncertain = [row["path"] for row in returns_plan], True
            else:
                masks, uncertain = _local_paths(views, s, pid, refs.get(pid, {}))
            spec = styles.get(pid,{})
            if not masks:
                paths, review, full = [[[0.,0.,0.,1.,1.]]], True, True
                partial = reduced = adjusted = False
                owners = [pid]
                absent, resumed = [[]], [[]]
                keys = [path_key(paths[0])]
                _offsets_for(spec, s, keys[0])  # Validate the time only. Never move full-frame coverage.
                break
            percent = spec.get("sizes",{}).get(s["id"],spec.get("size",100))
            reduced |= percent<100
            for index, path in enumerate(masks):
                # Preserve the original observation key so existing position
                # edits and manual selections survive upgraded gap handling.
                key = path_key(path)
                if returns_plan:
                    row = returns_plan[index]
                    gaps, returns = row["absent"], row["resumed"]
                else:
                    path, gaps, returns = mask_presence.automatic(
                        views.raw[s["id"]], s, actual, path, proxies.get(s.get("video")))
                absent.append(gaps)
                resumed.append(returns)
                partial |= any(r[3:]==[1.,1.] for r in path)
                points = _offsets_for(spec, s, key)
                paths.append(offset_path(resize_path(path, percent), points))
                adjusted |= any(dx != 0 or dy != 0 for _,dx,dy in points)
                owners.append(pid)
                keys.append(key)
            review |= uncertain
        result[s["id"]] = dict(mosaic=paths, mosaic_people=sorted(ids),mosaic_owners=owners,
                               mosaic_keys=keys, mosaic_adjusted=adjusted,
                               mosaic_review=review or partial or reduced or adjusted, mosaic_full=full,
                               mosaic_partial=partial, mosaic_reduced=reduced)
        if s.get("mask_links"):
            result[s["id"]]["mosaic_links"] = s["mask_links"]
        _presence(result[s["id"]], absent, resumed)
        _retrack_shot(state, s, result[s["id"]])
    return result
