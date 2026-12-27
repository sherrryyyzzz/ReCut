"""Prefer an uninterrupted angle through speech in a synchronized multicam edit.

This pass only re-ranks previously admitted automatic substitutions. The VAD
measures the presence of voice, never speaker identity. No time range changes.
"""
from collections import Counter
from functools import lru_cache
import subprocess

import cv2
import numpy as np

from .continuity import transition_score
from ..detection.mask_links import _local
from ..detection.return_views import _same_view, _tiles


@lru_cache(maxsize=8)
def _voices(file, duration):
    """Bound the decode and cache only a single activity flag per 20 ms."""
    from ..detection.speaker import _audio
    import webrtcvad
    with _audio(file[0], duration=duration) as proc:
        try:
            raw, _ = proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return
    if proc.returncode or len(raw) < (duration-.06)*64000:
        return
    samples = np.frombuffer(raw, dtype="<f4")
    if not np.isfinite(samples).all():
        return
    pcm = (np.clip(samples, -1., 1.) * 32767).astype("<i2")
    detector = webrtcvad.Vad(2)
    return bytes(detector.is_speech(frame.tobytes(), 16000)
                 for frame in pcm[:len(pcm)//320*320].reshape(-1, 320))


def _voice_track(doc, folder):
    mains = [v for v in doc.get("videos", ()) if v.get("role") == "main"]
    if len(mains) != 1 or not mains[0].get("audio"):
        return
    video = mains[0]
    duration = video.get("duration", 0.)
    if not 1. <= duration <= 300.:
        return
    file = _local(folder, video.get("proxy"), r"proxy/[A-Za-z0-9_-]+\.mp4")
    if file:
        try:
            return _voices(file, duration)
        except (OSError, ImportError, RuntimeError, ValueError):
            return


def _voiced(track, t):
    # Score both sides separately. A short pause near a syllable boundary
    # is a better place to change angle than the middle of a voiced run.
    i = round(t*50)
    if not 14 <= i <= len(track)-14:
        return 0.
    return min(sum(track[i-14:i])/14, sum(track[i:i+14])/14,
               sum(track[i-4:i+4])/8)


def _speaking(track, t):
    return _voiced(track, t) >= .75


@lru_cache(maxsize=96)
def _tiles_for(file):
    if file[2] <= 2_000_000:
        try:
            img = cv2.imdecode(np.fromfile(str(file[0]), np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                return _tiles(img)
        except (cv2.error, OSError):
            return


def _framing(shot, folder, disabled):
    size = 0 if disabled else shot.get("foreground_margin", 0)
    file = _local(folder, shot.get("thumb"), r"thumbs/[A-Za-z0-9_-]+\.jpg")
    return size, _tiles_for(file) if file else None


def _continuous(a, b, framings):
    """The master may already contain a copy of the adjacent alternate."""
    if a.get("view", {}).get("cuts") or b.get("view", {}).get("cuts"):
        return False
    ma, ta = framings[a["id"]]
    mb, tb = framings[b["id"]]
    if ma != mb or (transition_score(a, b) or 0) < 94:
        return False
    same_take = (a["video"] == b["video"] and abs(a["end"]-b["start"]) < .003
                 and (a["role"] == "alt" or b.get("cut") == "interval"))
    return same_take or (ta is not None and tb is not None and bool(_same_view(ta, tb)))


def _choices(row, by_id, pinned, blocked):
    """No new candidates, no masked/ambiguous views or changes to pinned edits."""
    source = by_id[row["id"]]
    use = row.get("use")
    fixed = {use: 0}
    if (not use or row["action"] != "replace" or row["id"] in pinned or row.get("crop")
            or len(row.get("candidates", ())) < 2):
        return fixed
    event = source.get("event")
    if not event or source.get("auto_event") != event:
        return fixed
    possible = {}
    for item in row["candidates"]:
        shot = by_id.get(item["id"])
        if (not shot or shot["role"] != "alt" or shot.get("paired") != source["id"]
                or shot.get("auto_event") != event or shot.get("event") != event
                or shot.get("hold") or shot.get("guard") or shot.get("exclude")
                or blocked in shot.get("people", ()) or item.get("mosaic")
                or not shot.get("view")):
            continue
        sync = shot.get("sync") or {}
        offset = sync.get("offset")
        if (sync.get("method") not in ("audio", "both") or (sync.get("score") or 0) < 70
                or not isinstance(offset, (int, float))
                or not abs(shot["start"]-source["start"]-offset) <= .055
                or abs((shot["end"]-shot["start"])-(source["end"]-source["start"])) > .003):
            continue
        # A rising participant may leave only a torso in a fixed close-up.
        # Avoid extending that angle merely because the prior view matched.
        reaction = shot.get("reaction") or {}
        if (shot["id"] != use and reaction.get("coverage", 1.) < .60
                and reaction.get("body", 1.) < .30):
            continue
        possible[item["id"]] = item["score"]
    if use not in possible:
        return fixed
    # Permit small compromises in angle score only, preserving original ties.
    return {use: 0, **{cid: score-possible[use]-.1 for cid, score in possible.items()
                       if cid != use and score >= possible[use]-6}}


def _talker(shot, track, start):
    # Weak cue on close-ups only. Don't extrapolate lip motion to a person
    # in a crowd or interpret a silent listener as a speech error.
    reaction = shot.get("reaction") or {}
    mouth = reaction.get("mouth")
    if (mouth is None or shot.get("view", {}).get("simultaneous") != 1
            or reaction.get("coverage", 0.) < .72 or reaction.get("clipped", 1.) > .08):
        return 0.
    voice = track[round(50*start):round(50*(start+shot["end"]-shot["start"]))]
    if not voice or sum(voice) < .70*len(voice):
        return 0.
    return 2.6 if mouth >= .18 else 0.


def _select(rows, by_id, columns, track, framings):
    """Use elapsed time in the current view to avoid a long, static reaction."""
    prior, history = {}, []
    for row in rows:
        start = by_id[row["id"]]["start"]
        penalty = 2. + 7. * _voiced(track, start)**3
        local, parents, edges = {}, {}, {}
        for cid, score in columns[row["id"]].items():
            shot = by_id[cid]
            if len(columns[row["id"]]) > 1:
                score += _talker(shot, track, start)
            length = round(100*(shot["end"]-shot["start"]))
            if not prior:
                local[cid, length] = score
                continue
            for key, total in prior.items():
                last, run = key
                if (last, cid) not in edges:
                    edges[last, cid] = _continuous(by_id[last], shot, framings)
                same = edges[last, cid]
                elapsed = run+length if same else length
                # During speech, stay on a well-rated synchronous angle. The
                # growing cost of a static hold can still justify switching.
                cost = 0. if same else penalty
                if same:
                    cost += .012*max(0, elapsed-1200)
                state = cid, min(elapsed, 1800)
                value = total+score-cost
                if state not in local or value > local[state]:
                    local[state], parents[state] = value, key
        prior = local
        history.append(parents)
    key = max(prior, key=prior.get)
    for row, parents in zip(reversed(rows), reversed(history)):
        cid = key[0]
        if cid != row["use"]:
            row["use"] = cid
            warning, marker, _ = row.get("reason", "").partition("，避开该画面。")
            prefix = warning + marker if marker and by_id[row["id"]].get("guard") else ""
            row["reason"] = prefix + "结合主片讲话、停顿和连续构图时长选择同期机位。"
        key = parents.get(key)


def refine(doc, shots, plan, folder):
    """Run after safety filtering, before applying the chosen foreground crops."""
    settings = doc["settings"]
    targets = settings.get("blocked", ())
    if len(targets) != 1 or settings.get("mosaic") or not plan:
        return
    by_id = {s["id"]: s for s in shots}
    pinned = set(settings.get("overrides", ())) | set(settings.get("edits", ()))
    counts = Counter(by_id[q["id"]].get("event") for q in plan)
    pinned.update(q["id"] for q in plan if counts[by_id[q["id"]].get("event")] != 1)
    columns = {q["id"]: _choices(q, by_id, pinned, targets[0]) for q in plan}
    if not any(len(c) > 1 for c in columns.values()):
        return
    folder = folder.resolve()
    track = _voice_track(doc, folder)
    if not track or not any(_speaking(track, by_id[q["id"]]["start"]) for q in plan):
        return
    framings = {cid: _framing(by_id[cid], folder, settings.get("disable_foreground"))
                for col in columns.values() for cid in col if cid}
    run = []
    for q in plan:
        if q.get("use"):
            run.append(q)
        elif run:
            _select(run, by_id, columns, track, framings)
            run = []
    if run:
        _select(run, by_id, columns, track, framings)


def _certified(shot, origin, target, pinned):
    """Require an independently admitted, uncropped synchronous portrait."""
    from .mosaic import targets
    sync = shot.get("sync") or {}
    view = shot.get("view") or {}
    offset = sync.get("offset")
    return (shot["role"] == "alt" and origin["role"] == "main"
            and shot.get("paired") == origin["id"] and shot["id"] not in pinned
            and origin["id"] not in pinned and bool(origin.get("event"))
            and origin["event"] == origin.get("auto_event") == shot.get("event") == shot.get("auto_event")
            and not any(s.get(k) for s in (shot, origin) for k in ("exclude", "mute"))
            and not any(shot.get(k) for k in ("hold", "guard", "distant_group", "foreground_margin"))
            and not targets(shot, {target}) and view.get("cuts") == 0 and view.get("simultaneous") == 1
            and (shot.get("reaction") or {}).get("coverage", 0) >= .9
            and sync.get("method") in ("audio", "both") and (sync.get("score") or 0) >= 70
            and isinstance(offset, (int, float))
            and all(abs(shot[k]-origin[k]-offset) < .04 for k in ("start", "end")))


def advance(doc, shots, plan, folder):
    """Move only a keep→replace cut to a nearby pause, preserving all sound.

    The left shot ends earlier. Its tail is shown by the continuous next
    camera only if that camera passed checks for BOTH entire intervals.
    """
    settings = doc["settings"]
    targets = settings.get("blocked", ())
    if len(targets) != 1 or settings.get("mosaic") or not any(q["action"] == "replace" for q in plan):
        return
    pinned = set(settings.get("overrides", ())) | set(settings.get("edits", ()))
    index = {s["id"]: s for s in shots}
    counts = Counter(index[q["id"]].get("event") for q in plan)
    pinned.update(q["id"] for q in plan if counts[index[q["id"]].get("event")] != 1)
    neighbors = {(s["video"], s["paired"]): s for s in shots if s.get("paired")}
    track = _voice_track(doc, folder.resolve())
    if not track:
        return
    for left, right in zip(plan, plan[1:]):
        if (left["action"] != "keep" or right["action"] != "replace"
                or left.get("crop") or right.get("crop") or right.get("lead_in")):
            continue
        first, second, take = index[left["id"]], index[right["id"]], index[right["use"]]
        prev = neighbors.get((take["video"], first["id"]))
        t = second["start"]
        if (not prev or first["video"] != second["video"] or first.get("foreground_margin")
                or abs(first["end"]-t) > .0001 or t-first["start"] < 3.
                or abs(prev["end"]-take["start"]) > .0001
                or not _certified(prev, first, targets[0], pinned)
                or not _certified(take, second, targets[0], pinned)
                or abs(prev["sync"]["offset"]-take["sync"]["offset"]) > .01
                or not _speaking(track, t)):
            continue
        framings = {s["id"]: _framing(s, folder.resolve(), settings.get("disable_foreground"))
                    for s in (first, take)}
        if _continuous(first, take, framings):
            continue
        # On a common grid for 25 and 30 fps. Prefer the nearest pause and
        # require a lull in the centre, not just a quieter neighbouring word.
        for delta in (.2, .4, .6, .8):
            i = round((t-delta)*50)
            if (i >= 14 and sum(track[i-4:i+4]) <= 4 and _voiced(track, t-delta) <= .5
                    and take["start"]-delta >= prev["start"]):
                right.update(lead_in=delta, lead_shot=prev["id"])
                right["reason"] = right["reason"].rstrip("。")+f"。同期近景提前 {delta:.1f} 秒切入，避开连续讲话。"
                break


def measure(doc, shots, plan, folder):
    """Estimate visible changes at planned joins on the main clock.

    Exclude jumps over a gap rather than pretending the omitted seconds are
    continuous. This is a proxy; no speaker or sentence identification.
    """
    folder = folder.resolve()
    by_id = {s["id"]: s for s in shots}
    track = _voice_track(doc, folder)
    disabled = doc["settings"].get("disable_foreground")
    framings = {q["use"]: _framing(by_id[q["use"]], folder, disabled)
                for q in plan if q.get("use")}
    events, gaps = [], []
    last = None
    longest, run = 0., 0.
    for pos, q in enumerate(plan):
        origin = by_id[q["id"]]
        if not q.get("use"):
            gaps.append([origin["start"], origin["end"]])
            last, run = None, 0.
            continue
        current = by_id[q["use"]]
        if last and not _continuous(last, current, framings):
            t = round(origin["start"]-q.get("lead_in", 0.), 6)
            events.append(dict(t=t, left=last["id"], right=current["id"],
                               voice=round(_voiced(track, t), 3) if track else None))
            run = 0.
        next_lead = plan[pos+1].get("lead_in", 0.) if pos+1 < len(plan) else 0.
        run += current["end"]-current["start"]+q.get("lead_in", 0.)-next_lead
        longest = max(longest, run)
        last = current
    return dict(cuts=len(events), speech_cuts=sum(e["voice"] >= .75 for e in events)
                if track else None, longest=round(longest, 3), events=events, gaps=gaps)
