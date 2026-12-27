"""Narrow exception to an appearance-only hold in a single-person close-up.

Operate only on the current mask plan. The candidate and its unresolved body
associations stay available for review and for all other editing policies.
"""
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np

from algorithms.detection import mask_links as links


def _portrait(raw):
    """Require one large directly observed face from start to finish."""
    view = raw.get("view", {})
    people = raw.get("face_people", ())
    if (len(people) != 1 or view.get("simultaneous") != 1 or view.get("cuts") != 0
            or raw.get("distant_group") or set(raw.get("observed", ())) != set(people)
            or set(raw.get("tracks", ())) != set(people)):
        return
    pid = people[0]
    rows = links._tracks(raw).get(pid, ())
    length = raw["end"] - raw["start"]
    if (length < 1.5 or len(rows) < 8 or raw.get("incomplete", {}).get(pid)
            or rows[0][0] > .12 or length - rows[-1][0] > .30
            or any(not 0 < b[0]-a[0] <= .30 for a,b in zip(rows, rows[1:]))
            or any(w < .10 or h < .20 for _,x,y,w,h in rows)):
        return
    return pid, rows


def _overlaps(path, rows, length):
    """Only a sustained, unbroken upper-body track containing that face."""
    points = path.get("points", ())
    direct = path.get("observed", ())
    if (len(path.get("support", ())) != 1 or len(direct) < 5
            or direct[-1] - direct[0] < length * .75
            or any(not 0 < b-a <= .45 for a,b in zip(direct, direct[1:]))
            or not set(direct).issubset(p[0] for p in points)):
        return False
    times = [r[0] for r in rows]
    for t,x,y,w,h in points:
        i = bisect_left(times, t)
        at,u,v,a,b = min(rows[max(0,i-1):i+1], key=lambda r: abs(r[0]-t))
        if not (abs(at-t) <= .16 and abs((u+a/2)-(x+w/2)) <= w*.18
                and .25*w <= a <= .8*w and .30*h <= b <= .90*h
                and y-.05*h <= v and v+b/2 <= y+.5*h):
            return False
    return True


def _candidate(shot, target):
    if (shot.get("guard") or shot.get("guard_ids") or shot.get("mask_links")
            or target in shot["people"] or len(shot.get("bodies", ())) != 1):
        return False
    body = shot["bodies"][0]
    return (body.get("method") == "review" and not body.get("anchor") and not body.get("uniform")
            and not body.get("manual") and body["owner"] == body["person"]
            and shot.get("hold") == [body["id"]]
            and shot.get("hold_ids") == {body["owner"]: [target]})


def _distinct(first, second, other, witness):
    # A failed link score alone never disproves an identity. Both people need
    # a second positive portrait, with every real frame separated across them.
    if any(m is None or len(m) != 3 or not np.min(m @ m.T) >= .60
           for m in (first, second, other, witness)):
        return False
    return (links._score(first, second) >= .65 and links._score(other, witness) >= .65
            and all(np.max(a @ b.T) < .35 for a in (first, second) for b in (other, witness)))


def resolve(doc, shots, folder):
    state = doc["settings"]
    selected = state.get("mosaic", ())
    if len(selected) != 1 or set(selected) != set(state["blocked"]):
        return
    target = selected[0]
    # The picker temporarily removes the edited style. Check its saved seeds too.
    specs = [source.get(target, {}) for source in
             (state.get("mosaic_styles", {}), doc.get("_mask_seed_styles", {}))]
    candidates = [s for s in shots if s.get("hold") and _candidate(s, target)]
    if not candidates:
        return

    raw = {s["id"]: s for s in doc["shots"]}
    files = {v["id"]: links._local(Path(folder).absolute(), v.get("proxy"),
                                    r"proxy/[A-Za-z0-9_-]+\.mp4")
             for v in doc.get("videos", ())}
    portraits = defaultdict(list)
    rows = {}
    for shot in shots:
        sid = shot["id"]
        if (shot is raw[sid] or shot.get("role") != "main" or shot.get("exclude")
                or not files.get(shot.get("video")) or shot.get("guard") or shot.get("guard_ids")
                or state.get("edits", {}).get(sid) or sid in state.get("overrides", {})
                or any(sid in spec.get(key, {}) for spec in specs for key in ("retracks", "offsets", "sizes"))
                or any(b.get("manual") or b["id"] in state.get("dismissed", {})
                       for b in shot.get("bodies", ()))):
            continue
        portrait = _portrait(raw[sid])
        if portrait and (portrait[0] == target or not shot.get("mask_links")):
            pid, rows[sid] = portrait
            portraits[pid].append(sid)
    if len(portraits[target]) < 2:
        return
    for ids in portraits.values():
        ids.sort(key=lambda sid: -links._quality(rows[sid]))
    first, second = portraits[target][:2]
    anchors = {b["id"] for i in (first, second) for b in raw[i].get("bodies", ())
               if b.get("anchor") == target and b["person"] == target}
    if not anchors:
        return

    def evidence(sid):
        s = raw[sid]
        return links._evidence(files[s["video"]], s["start"], rows[sid], source=True)

    # Bound the extra decoding, and share the recognizer's cache and lock.
    with links._gate:
        for shot in candidates[:8]:
            sid = shot["id"]
            if sid not in rows:
                continue
            other = raw[sid]["face_people"][0]
            witness = next((i for i in portraits[other] if i != sid), None)
            body = shot["bodies"][0]
            if (not witness or not _overlaps(body["path"], rows[sid], shot["end"]-shot["start"])):
                continue
            # The very reference responsible for this hold must be anchored
            # to one of the selected person's corroborated portraits.
            if not any(c["candidate"] == target and c["reference"] in anchors
                       for c in body.get("choices", ())):
                continue
            if _distinct(evidence(first), evidence(second), evidence(sid), evidence(witness)):
                shot["hold"] = []
                shot.pop("hold_ids", None)
                shot["mask_conflict_review"] = True
