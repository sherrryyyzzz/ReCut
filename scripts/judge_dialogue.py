"""Evaluate an already chosen edit against independent meeting labels.

Use seconds on the original excerpt clock, even if a section was omitted.
Only an identified close-up counts. A group view is not a listener or speaker
hit. Word spans approximate speech. A gap in words need not be silent audio.
Never pass this label file or these scores to an editing algorithm.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


def _pct(n, d):
    return round(100*n/d, 2) if d > 1.e-6 else None


def _covers(record, t):
    return record["start"] <= t < record["end"]


def _runs(plan, cameras, duration):
    lookup = {camera: p for p, camera in cameras.items() if camera}
    cursor, views = 0., []
    for row in plan:
        a, b = row["start"], row["end"]
        if not (math.isfinite(a) and math.isfinite(b) and cursor-1.e-6 <= a < b <= duration+1.e-6):
            raise ValueError(f"Invalid source-clock range {a}..{b}")
        person = row["agent"]
        person = lookup.get(person, person)
        if person is not None and person not in cameras:
            raise ValueError(f"Unknown seat {person}")
        if views and person and views[-1]["agent"] == person and abs(a-cursor) <= 1.e-6:
            views[-1]["end"] = b
        else:
            views.append(dict(start=a, end=b, agent=person))
        cursor = b
    return views


def _marks(labels, views):
    """Split only at metadata changes. No frame-grid or seek rounding."""
    times = {0., labels["duration"]}
    groups = ("gestures", "focus", "focus_known", "head_known", "offscreen")
    for records in [views] + [labels.get(key, ()) for key in groups]:
        for event in records:
            times.update((event["start"], event["end"]))
    for spans in labels["spoken"].values():
        for a, b in spans:
            times.update((a, b))
    if not all(math.isfinite(t) and 0 <= t <= labels["duration"] for t in times):
        raise ValueError("Reference data outside the excerpt clock")
    cuts = sorted(times)
    return zip(cuts, cuts[1:])


def _listener(c):
    return dict(listener_s=round(c["listener"], 3),
                gaze_known_s=round(c["gaze_known"], 3),
                gazing_at_speaker_s=round(c["gaze"], 3) if c["gaze_known"] else None,
                gazing_pct=_pct(c["gaze"], c["gaze_known"]),
                gaze_missing_s=round(c["listener"]-c["gaze_known"], 3),
                head_missing_s=round(c["listener"]-c["head_known"], 3))


def judge(labels, plan, blocked=None):
    """plan rows have start/end plus agent A-D, CloseupN, or None.

    For eligible_s exclude the blocked seat and known off-camera moments.
    Also report all_solo including those moments. Never infer gaze from
    turn-taking. A nod must be mostly within another person's solo turn,
    with no overlap at all with the nodding participant's own speech.
    The broader reaction metric also allows recorded listener actions that
    carry through a pause. No owning speaker, hidden or unknown time counts.
    """
    camera = labels["camera"]
    if set(labels["spoken"]) != set(camera):
        raise ValueError("Expected one complete word track for every seat")
    if blocked is not None and blocked not in camera:
        raise ValueError("Unknown excluded participant")
    duration = labels["duration"]
    views = _runs(plan, camera, duration)
    counts, all_solo, eligible, matched = (Counter() for _ in range(4))
    listeners, denied = Counter(), Counter()
    actions = [r for r in labels.get("gestures", ()) if r.get("form") and r["agent"] != blocked]
    event_counts = [Counter() for r in actions]
    for a, b in _marks(labels, views):
        t, dt = (a+b)/2, b-a

        def active(key, person):
            return any(e["agent"] == person and _covers(e, t) for e in labels.get(key, ()))

        view = next((v for v in views if _covers(v, t)), None)
        person = view["agent"] if view else None
        if not view:
            counts["gap"] += dt
        elif not person:
            counts["non_closeup"] += dt
        elif active("offscreen", person):
            counts["offscreen"] += dt
        if person and person == blocked:
            counts["blocked_shown"] += dt
        voices = {p for p, spans in labels["spoken"].items() if any(x <= t < y for x, y in spans)}
        speaker = next(iter(voices)) if len(voices) == 1 else None
        for action, score in zip(actions, event_counts):
            if not _covers(action, t):
                continue
            owner = action["agent"]
            if owner in voices:
                score["own"] += dt
            elif not active("offscreen", owner):
                if not any(x < action["end"] and y > action["start"] for x,y in labels.get("unknown", ())):
                    score["visible"] += dt
                    if owner == person:
                        score["reaction"] += dt
                if speaker:
                    score["valid"] += dt
                    if owner == person:
                        score["shown"] += dt
        if speaker is None:
            counts["overlap" if voices else "no_words"] += dt
            continue
        if speaker == blocked:
            counts["blocked_solo"] += dt
        else:
            all_solo[speaker] += dt
            if not active("offscreen", speaker):
                eligible[speaker] += dt
                if person == speaker:
                    matched[speaker] += dt
        if not person or person == blocked or person == speaker or active("offscreen", person):
            continue
        looks = any(e["agent"] == person and e["looks_at"] == speaker and _covers(e, t)
                    for e in labels.get("focus", ()))
        for dest in ([listeners, denied] if speaker == blocked else [listeners]):
            dest["listener"] += dt
            if looks or active("focus_known", person):
                dest["gaze_known"] += dt
                if looks:
                    dest["gaze"] += dt
            if active("head_known", person) or active("gestures", person):
                dest["head_known"] += dt

    events, reactions = [], []
    for action, score in zip(actions, event_counts):
        half = (action["end"]-action["start"])*.5
        if half <= 0 or score["own"] > 1.e-6:
            continue
        if score["visible"]+1.e-6 >= half:
            reactions.append(dict(agent=action["agent"], form=action["form"],
                                  start=action["start"], end=action["end"],
                                  shown_s=round(score["reaction"], 3), hit=score["reaction"]+1.e-6 >= half))
        if action["form"] == "nod" and score["valid"]+1.e-6 >= half:
            events.append(dict(agent=action["agent"], start=action["start"], end=action["end"],
                               shown_s=round(score["shown"], 3), hit=score["shown"]+1.e-6 >= half))
    lengths = [v["end"]-v["start"] for v in views if v["agent"]]
    all_s, valid, hits = sum(all_solo.values()), sum(eligible.values()), sum(matched.values())
    return dict(duration_s=duration, eligible_s=round(valid, 3), matched_s=round(hits, 3),
                matched_pct=_pct(hits, valid), all_solo_s=round(all_s, 3),
                all_solo_pct=_pct(hits, all_s), solo_off_camera_s=round(all_s-valid, 3),
                blocked_solo_s=round(counts["blocked_solo"], 3),
                each={p: dict(eligible_s=round(eligible[p], 3), matched_s=round(matched[p], 3),
                              matched_pct=_pct(matched[p], eligible[p])) for p in camera if p != blocked},
                closeup_s=round(sum(lengths), 3), longest_s=round(max(lengths, default=0.), 3),
                runs=len(lengths), runs_over_12s=sum(t > 12.+1.e-6 for t in lengths),
                runs_under_2s=sum(t < 2.-1.e-6 for t in lengths),
                no_word_s=round(counts["no_words"], 3), overlap_s=round(counts["overlap"], 3),
                cut_gap_s=round(counts["gap"], 3), non_closeup_s=round(counts["non_closeup"], 3),
                shown_off_camera_s=round(counts["offscreen"], 3),
                blocked_closeup_s=round(counts["blocked_shown"], 3),
                **_listener(listeners), when_blocked_speaks=_listener(denied),
                reaction_total=len(reactions), reaction_hits=sum(e["hit"] for e in reactions),
                reaction_events=reactions,
                nod_total=len(events), nod_hits=sum(e["hit"] for e in events), nod_events=events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("blocked", nargs="?")
    args = parser.parse_args()
    annotation = json.loads(args.labels.read_text(encoding="utf8"))
    data = json.loads(args.plan.read_text(encoding="utf8"))
    rows = data.get("timeline", data.get("rows")) if isinstance(data, dict) else data
    if isinstance(data, dict) and not args.blocked:
        args.blocked = data.get("blocked")
    print(json.dumps(judge(annotation, rows, args.blocked), indent=2, allow_nan=False))
