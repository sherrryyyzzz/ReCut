"""Score the precommitted cuts only after both sealed movies exist."""
from collections import Counter
from datetime import datetime
import argparse
import json

import cv2

from scripts.blind_lock import digest, verify, WORK, OUT
from scripts.blind_select import consecutive, turns
from scripts.turn_meeting import read, write
from scripts.score_turns import score, recognition, intersection
from scripts import turn_compare, verify_turns


def evaluate(labels,info):
    result = score(labels,info)
    result["interrupted"] = recognition(labels["exclusive"],info["interrupted"])
    seats = labels["solo"]
    selected = [p for p,n in seats.items() if 0 < n <= .15*sum(seats.values())]
    short = result["brief"]
    linked = consecutive(labels,short)
    chain = [e for e in short if (e["start"],e["agent"]) in linked]
    count = Counter(t[0]["agent"] for t in turns(labels))
    result["turns"] = {p:count[p] for p in seats}
    result["fewest_turns"] = [p for p,n in count.items() if n==min(count.values())]
    result["rare_seats"] = selected
    for name,people in (("rare",selected),("fewest",result["fewest_turns"])):
        reference = [e for e in labels["exclusive"] if e["agent"] in people]
        result[name] = recognition(reference,info["speakers"])
    result["chain"] = dict(total=len(chain),hits=sum(e["shown"]["pct"]>=50 for e in chain),
                           correct=sum(e["recognized"]["pct"]>=50 for e in chain),turns=chain)
    return result


def moments(data):
    """Three excerpts for consecutive speech, listener movement and cut differences.

    Use the same reward for a difference regardless of which version is better.
    Score the entire recording independently of this preview.
    """
    ref = data["after"]["scores"]
    views = [data[p]["timeline"] for p in ("before","after")]
    intervals = []
    for a in views[0]:
        for b in views[1]:
            if a["agent"]!=b["agent"] and intersection(a,b)>0:
                intervals.append(dict(start=max(a["start"],b["start"]),end=min(a["end"],b["end"])))
    chosen = []
    for events in (ref["chain"]["turns"] or ref["brief"],ref["reaction_events"],intervals):
        def merit(a):
            slot = dict(start=a,end=a+10)
            full = sum(a+.2<=e["start"] and e["end"]<=a+9.8 for e in events)
            area = sum(intersection(slot,e) for e in events)
            diff = sum(intersection(slot,e) for e in intervals)
            return (full,round(area,3),round(diff,3),-a)
        options = [a for a in range(int(data["labels"]["duration"])-9)
                   if all(b<=a or a+10<=c for c,b in chosen)]
        start = max(options,key=merit)
        chosen.append([start,start+10])
    return sorted(chosen),round(sum(e["end"]-e["start"] for e in intervals),3)


def grade():
    seal = read(OUT/"sealed.json")
    assert verify()==seal["freeze"]
    assert all(digest(OUT/k)==v for k,v in seal["files"].items())
    m = seal["selection"]["meeting"]
    ref = WORK/"refs"/(m+".json")
    proof = read(OUT/"selection-proof.json")
    assert proof["recorded"] < seal["exported"] and proof["selection"] == seal["selection"]
    assert proof["sha256"] == digest(ref) and proof["selection_sha"] == digest(WORK/"selection.json")
    assert proof["selector"] == digest(WORK.parents[2]/"scripts/blind_select.py")
    labels = read(ref)
    assert labels["meeting"]==m and labels["camera"]==seal["selection"]["camera"]
    assert labels["duration"]==seal["selection"]["seconds"]
    write(OUT/"labels.json",labels)
    data = dict(fps=30,blind=True,labels=labels)
    for phase in ("before","after"):
        info = read(OUT/(phase+".json"))
        assert read(OUT/(phase+"-check.json"))["ok"]
        scores = evaluate(labels,info)
        assert not scores["blocked_closeup_s"] and not scores["cut_gap_s"]
        write(OUT/(phase+"-scores.json"),scores)
        data[phase] = dict(scores=scores,**{k:info[k] for k in ("timeline","blocked","speakers")})
        print(phase,scores["speaker"],scores["rare"],scores["chain"]["hits"],scores["chain"]["total"])
        print({k:scores[k] for k in ("turns","matched_pct","brief_hits","brief_total","reaction_total",
                                     "full_reactions","padded_reactions","cuts","inside_turn","longest_s")})
    encoded = json.dumps(data,ensure_ascii=False,allow_nan=False)
    (OUT/"stats.js").write_text("window.DIALOGUE="+encoded+";\n",encoding="utf8")
    clips,diff = moments(data)
    reference = dict(labels_sha256=digest(ref), scored=datetime.now().astimezone().isoformat(timespec="seconds"),
                     differences_s=diff,highlights=clips)
    write(OUT/"evaluation.json",reference)
    print(reference,flush=True)
    return data,clips


def validate(clips):
    source = WORK/"source/mix.wav"
    ok = verify_turns.verify(OUT,source,read(OUT/"labels.json")["duration"]*30,False,clips)
    if not ok:
        report = read(OUT/"validation.json")
        panels = report["comparison"]["panels"]
        if (all(report[k]["ok"] for k in ("before","after","highlights"))
                and report["comparison"]["original_audio"]["ok"] and not panels["distinct_pairs"]
                and not panels["mismatches"] and read(OUT/"evaluation.json")["differences_s"]==0):
            panels["note"]="Identical camera selection. No distinct frames to test left/right order."
            write(OUT/"validation.json",report)
            print(panels["note"])
        else:
            raise ValueError("Audio or picture verification failed")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.check:
        verify()
        cuts = read(OUT/"evaluation.json")["highlights"]
    else:
        result,cuts = grade()
        meta = read(WORK/"meeting/source.json")
        turn_compare.render(OUT,result,meta,False)
        turn_compare.highlights(meta["credit"],cuts,OUT)
    validate(cuts)
