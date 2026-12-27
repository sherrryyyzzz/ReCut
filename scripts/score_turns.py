"""Only offline: score speakers, complete reactions, insertions and pacing."""
from .judge_dialogue import judge, _runs


def intersection(a,b):
    return max(0.,min(a["end"],b["end"])-max(a["start"],b["start"]))


def recognition(reference, predictions):
    """The denominator includes both incorrect and unanswered solo speech."""
    total = sum(e["end"]-e["start"] for e in reference)
    correct = wrong = 0.
    for e in reference:
        for vote in predictions:
            if vote["agent"] is None:
                continue
            if vote["agent"] == e["agent"]:
                correct += intersection(e,vote)
            else:
                wrong += intersection(e,vote)
    return dict(solo_s=round(total,3),correct_s=round(correct,3),wrong_s=round(wrong,3),
                unknown_s=round(max(0.,total-correct-wrong),3),
                pct=round(100*correct/total,2) if total else None)


def masked_reference(reference, intervals):
    """Union same-person occlusions before intersecting with the solo intervals."""
    result = []
    for ref in reference:
        cursor = ref["start"]
        for region in sorted(intervals,key=lambda x:x["start"]):
            if region["agent"]==ref["agent"]:
                a,b = max(cursor,region["start"]),min(ref["end"],region["end"])
                if a < b:
                    result.append(dict(agent=ref["agent"],start=a,end=b))
                    cursor = b
    return result


def short_turns(labels, blocked):
    """Count intervening turns with 0.2–2 s of speech, not isolated word shards."""
    turns = []
    for e in labels["exclusive"]:
        if not turns or turns[-1][0]["agent"] != e["agent"]:
            turns.append([])
        turns[-1].append(e)
    return [turn for turn in turns[1:-1] if turn[0]["agent"] != blocked and
            .20-1.e-6 <= sum(e["end"]-e["start"] for e in turn) <= 2.+1.e-6]


def score(labels,info):
    plan, blocked = info["timeline"],info["blocked"]
    speakers = info.get("speakers",())
    views = _runs(plan, labels["camera"], labels["duration"])
    result = judge(labels,plan,blocked)
    refs = labels["exclusive"]
    result["speaker"] = recognition(refs,speakers)
    result["each_speaker"] = {p:recognition([e for e in refs if e["agent"]==p],speakers)
                              for p in labels["camera"]}
    for field in ("occluded","profile"):
        result[field] = recognition(masked_reference(refs,labels.get(field,())),speakers)
    events = result["reaction_events"]
    for e in events:
        held = [v for v in views if v["agent"]==e["agent"] and
                v["start"]<=e["start"]+1.e-6 and v["end"]>=e["end"]-1.e-6]
        e["complete"] = bool(held)
        e["with_context"] = any(v["start"]+.20<=e["start"]+1.e-6 and
                                v["end"]-.20>=e["end"]-1.e-6 for v in held)
    result["full_reactions"] = sum(e["complete"] for e in events)
    result["padded_reactions"] = sum(e["with_context"] for e in events)
    result["cuts"] = max(0,len(views)-1)
    result["inside_turn"] = sum(any(a+.35<v["start"]<b-.35 for spans in labels["spoken"].values()
                                    for a,b in spans) for v in views[1:])
    result["brief"] = []
    for turn in short_turns(labels,blocked):
        shown = recognition(turn,views)
        result["brief"].append(dict(agent=turn[0]["agent"],start=turn[0]["start"],end=turn[-1]["end"],
                                    recognized=recognition(turn,speakers),shown=shown))
    result["brief_hits"] = sum(r["shown"]["pct"]>=50 for r in result["brief"])
    result["brief_total"] = len(result["brief"])
    return result
