"""Correct short switches on one uninterrupted, isolated head/torso track.

No appearance vectors are persisted. A body can support local continuity, but
a similar shirt in another shot is never a reason to collapse two identities.
"""
from collections import Counter, defaultdict


def _iou(first, second):
    _, x, y, w, h = first
    _, u, v, a, b = second
    inter = max(0., min(x+w,u+a)-max(x,u))*max(0., min(y+h,v+b)-max(y,v))
    return inter/max(1e-8, w*h+a*b-inter)


def _stable_body(tr):
    if (len(tr.spans) != 1 or len(tr.observed) < 4 or
            tr.shot.get("view", {}).get("cuts") or len(tr.faces) < 2):
        return False
    # Identity switches near a tracking reset, a rapid pan or two crossing
    # bodies must remain visible for review.
    return all(0 < b[0]-a[0] <= .32 and _iou(a,b) >= .56
               for a,b in zip(tr.rows,tr.rows[1:]))


def _edges(tr):
    """Only contiguous, directly supported face switches on one tracked body."""
    shot = tr.shot
    rows = []
    for pid, votes in tr.faces.items():
        observed = shot["observed"].get(pid, ())
        if len(observed) != votes:
            return Counter()
        pts = {p[0]:p for p in shot["tracks"].get(pid, ())}
        for t in observed:
            if t not in pts:
                return Counter()
            rows.append((t,pid,pts[t]))
    rows.sort()
    if len({t for t,_,_ in rows}) != len(rows):
        return Counter()
    counts = Counter()
    for (t,pid,a),(u,key,b) in zip(rows,rows[1:]):
        if pid == key or u-t > .24 or min(a[4],b[4]) < .095:
            continue
        if _iou(a,b) >= .58:
            counts[tuple(sorted((pid,key)))] += 1
    return counts


def collapse_fragments(doc, tracks):
    """Join only a short local fragment with repeated, unambiguous evidence."""
    counts = Counter(k for shot in doc["shots"] for k in shot["people"])
    others = defaultdict(list)
    for tr in tracks:
        others[tr.shot["id"]].append(tr)
    retired = set()
    for tr in tracks:
        if not _stable_body(tr):
            continue
        # Reject any possible crossing, even if its face was not detected.
        neighbours = others[tr.shot["id"]]
        if any(other is not tr and any(abs(r[0]-q[0]) <= .08 and _iou(r,q) > .14
                   for q in other.rows for r in tr.rows) for other in neighbours):
            continue
        who, n = tr.faces.most_common(1)[0]
        if n < 5 or n < .60*sum(tr.faces.values()):
            continue
        s = tr.shot
        links = _edges(tr)
        for pid, votes in list(tr.faces.items()):
            if (pid == who or counts[pid] != 1 or votes > min(n*.45, 9)
                    or links[tuple(sorted((pid,who)))] < 2):
                continue
            # Half-open visibility intervals include optical-flow-only frames.
            spans = s["support"]
            if any(a < (d if d is not None else float("inf")) and
                   c < (b if b is not None else float("inf"))
                   for a,b in spans[pid] for c,d in spans[who]):
                continue
            if any(pid in other.faces for other in neighbours if other is not tr):
                continue
            for key in ("tracks","support","observed"):
                s[key][who] = sorted(s[key][who]+s[key].pop(pid))
            s["people"].remove(pid)
            s["incomplete"].pop(pid,None)
            s["incomplete"][who] = True
            s.setdefault("joined_fragments", []).append(dict(target=who, observations=votes))
            tr.faces[who] += tr.faces.pop(pid)
            retired.add(pid)
    if retired:
        doc["people"] = [p for p in doc["people"] if p["id"] not in retired]
    return len(retired)
