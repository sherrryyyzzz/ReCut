"""Resolve manual body assignments before planning, previewing or exporting."""
from collections import defaultdict


def flag_distant_groups(doc, weak_ids):
    """Treat small faces as unresolved observations, never as a positive ID match."""
    for s in doc["shots"]:
        small=set(s.get("face_people",s["people"])) & weak_ids
        groups=s.get("view",{}).get("simultaneous",0)
        bodies=[b for b in s.get("bodies",[]) if b["samples"]>=2]
        # At least two simultaneous small detections or several people without
        # usable faces. A single new close-up is not evidence of a group.
        crowded=(groups>=2 and len(small)>=2)
        tiny=[b for b in bodies if max((p[4] for p in b["path"]["points"]),default=1)<.48]
        crowded |= any(a["start"]<b["end"] and b["start"]<a["end"]
                       for i,a in enumerate(tiny) for b in tiny[i+1:])
        # A group can include a partly hidden participant even when the
        # other people have also been seen up close in a different shot.
        sizes = [r[4] for rows in s.get("tracks",{}).values() for r in rows]
        unresolved_wide = (groups>=3 and sizes and
                           sum(h<=.12 for h in sizes)>=.75*len(sizes))
        if unresolved_wide or (crowded and (small or any(not b.get("anchor") for b in tiny))):
            s["distant_group"]=True
    # Keep all the raw tracks accessible for inspection, but separate identifiers
    # seen only at low resolution from the useful close-up portraits.
    distant={p for s in doc["shots"] if s.get("distant_group") for p in s["people"]}
    clear={p for s in doc["shots"] if not s.get("distant_group") for p in s["people"]}
    reliable={b["person"] for s in doc["shots"] for b in s.get("bodies",[])
              if b.get("anchor") or b["samples"]>=2 or b["end"]-b["start"]>=.20}
    for person in doc["people"]:
        key=person["id"]
        if key in distant-clear:
            person["distant"]=True
        elif key.startswith("b") and key not in reliable:
            person["fleeting"]=True


def resolve(shots, state, persons):
    bindings = state.get("bindings", {})
    raw = {b["id"]:b for s in shots for b in s.get("bodies", [])}
    if not set(bindings) <= raw.keys() or not set(bindings.values()) <= persons:
        raise ValueError("全身轨迹或目标人物不存在")
    dismissed = state.get("dismissed", {})
    for key, skipped in dismissed.items():
        b = raw.get(key)
        choices = {c["reference"] for c in b.get("choices", [])} if b else set()
        # The last remaining candidate is resolved with an explicit binding.
        if (not choices or not set(skipped) < choices or key in bindings
                or len(set(skipped)) != len(skipped)):
            raise ValueError("此轨迹的待核对候选已变化，请重新核对")
    blocked = set(state["blocked"])
    holds = defaultdict(set)
    risks = defaultdict(set)
    for key, body in raw.items():
        body["owner"] = bindings.get(key, body["person"])
        body["manual"] = key in bindings
    for key, body in raw.items():
        if body["method"] != "review" or body["manual"]:
            continue
        # Symmetric safeguards. Restricting either one of two possible IDs
        # puts the other's shots on hold until this proposal is resolved.
        owner = body["owner"]
        if body.get("choices"):
            open_choices = [c for c in body["choices"] if c["reference"] not in dismissed.get(key, [])]
            candidates = {c["candidate"] for c in open_choices}
            candidates.update(raw[c["reference"]]["owner"] for c in open_choices)
        else:
            candidates = set(body["possible"])
            if body.get("reference") in raw:
                candidates.add(raw[body["reference"]]["owner"])
        if candidates & blocked:
            holds[owner].add(key)
            risks[owner].update(candidates & blocked)
        if owner in blocked:
            for pid in candidates:
                holds[pid].add(key)
                risks[pid].add(owner)
    for shot in shots:
        if shot.get("bodies"):
            group = defaultdict(list)
            for body in shot["bodies"]:
                pid = body["owner"]
                for other in group[pid]:
                    if any(a < d and c < b for a, b in body["path"]["support"]
                           for c, d in other["path"]["support"]):
                        raise ValueError("同一画面中已有此人的另一条全身轨迹，请分别标记")
                group[pid].append(body)
            shot["people"] = list(dict.fromkeys(shot["face_people"] + list(group)))
            # For crop planning use the entire detected body instead of the
            # smaller face. Fragmented body tracks are never crop candidates.
            for pid, parts in group.items():
                path = parts[0]["path"]
                shot["tracks"][pid] = path["points"]
                if len(parts) > 1 or len(path["support"]) != 1:
                    shot["incomplete"][pid] = True
                else:
                    start, end = path["support"][0]
                    if start > .05 or end < shot["end"] - shot["start"] - .00001:
                        shot["incomplete"][pid] = True
                    else:
                        shot["incomplete"].pop(pid, None)
        edit = state["edits"].get(shot["id"], {})
        if "people" in edit and not set(edit["people"]) <= persons:
            raise ValueError("镜头包含未登记人物")
        cleared=set(edit.get("cleared",[]))
        if not cleared <= persons:
            raise ValueError("远景核对包含未登记人物")
        shot.update(edit)
        missing = blocked-cleared
        # With mixed policies a known masked face must never silence the
        # warning about a second, unconfirmed person in the same shot.
        if state.get("mosaic"):
            missing.difference_update(shot["people"])
        returning = missing.intersection(shot.get("return_risks", ()))
        matched = missing.intersection(shot.get("portrait_matches",{}))
        if (matched or returning or (shot.get("distant_group") and missing)) and (
                state.get("mosaic") or not blocked.intersection(shot["people"])):
            shot["guard"]=True
            if state.get("mosaic"):
                shot["guard_ids"]=sorted(missing if shot.get("distant_group") else matched|returning)
            if matched:
                shot["guard_reason"]="portrait"
            elif returning:
                shot["guard_reason"]="return"
        if holds:
            shot["hold"] = sorted({key for pid in shot["people"] for key in holds.get(pid, ())})
            if state.get("mosaic") and shot["hold"]:
                shot["hold_ids"]={pid:sorted(risks[pid]) for pid in shot["people"] if risks.get(pid)}


def positions(shot):
    """Return both raw paths separately, leaving review decisions to the editor."""
    result = {key:shot.get(key, {}) for key in ("tracks", "observed", "support")}
    result["tracking"] = shot.get("tracking")
    result["incomplete"] = list(shot.get("incomplete", {}))
    result["bodies"] = {b["id"]: b["path"] for b in shot.get("bodies", [])}
    return result
