"""Offline-only timing and conflict metrics. Read the labels only after the two cuts are sealed."""
from scripts.judge_dialogue import _runs
from scripts.score_turns import intersection, recognition, short_turns
from scripts.turn_meeting import read, write


def timing(event, views):
    visible = [v for v in views if v["agent"] == event["agent"] and intersection(v, event) > 0]
    if not visible:
        return dict(status="missed", delay_ms=None, remaining_ms=None)
    delta = round(1000 * (visible[0]["start"] - event["start"]))
    return dict(status="late" if delta > 0 else "on_time", delay_ms=delta,
                remaining_ms=round(1000 * (visible[0]["end"] - event["end"])))


def stats(events):
    return {state: sum(e["status"] == state for e in events) for state in ("on_time", "late", "missed")}


def metrics(labels, plan, scores):
    pictures = _runs(plan["timeline"], labels["camera"], labels["duration"])
    reactions = [dict(**e, **timing(e, pictures)) for e in scores["reaction_events"]]
    turns = short_turns(labels, plan["blocked"])
    chain = {(r["start"], r["agent"]) for r in scores["chain"]["turns"]}
    rare = set(scores["rare_seats"]) - {plan["blocked"]}
    eligible = [e for e in labels["exclusive"] if e["agent"] in rare]
    brief = []
    for turn, row in zip(turns, scores["brief"], strict=True):
        event = {k: row[k] for k in ("start", "end", "agent")}
        conflicts = [dict(agent=g["agent"], start=g["start"],
                          overlap_s=round(sum(intersection(e, g) for e in turn), 4))
                     for g in reactions if g["agent"] != row["agent"] and
                     any(intersection(e, g) > 0 for e in turn)]
        brief.append(dict(**event, **timing(event, pictures), conflicts=conflicts,
                          hit=row["shown"]["pct"] >= 50, shown_pct=row["shown"]["pct"],
                          rare=row["agent"] in rare, linked=(row["start"], row["agent"]) in chain))
    return dict(reactions=stats(reactions), reaction_detail=reactions, brief=stats(brief),
                brief_detail=brief, rare_seats=sorted(rare), rare_on_camera=recognition(eligible, pictures),
                rare_recognized=recognition(eligible, plan["speakers"]))


def summarize(root, check=False):
    assert read(root / "sealed.json")["exported"] <= read(root / "evaluation.json")["scored"]
    ref = read(root / "labels.json")
    values = {phase: metrics(ref, read(root / (phase + ".json")), read(root / (phase + "-scores.json")))
              for phase in ("before", "after")}
    if check:
        assert read(root / "timing.json") == values
    else:
        write(root / "timing.json", values)
