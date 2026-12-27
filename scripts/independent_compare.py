"""Offline only. Both renders and timelines must be sealed before reading any answers."""
import argparse
from contextlib import contextmanager
from io import BytesIO
import json
from unittest.mock import patch

import cv2

from algorithms.video import engine
from scripts import turn_compare, verify_turns as vt
from scripts.blind_compare import evaluate, moments
from scripts.score_turns import intersection, recognition
from scripts.turn_meeting import read, write
from scripts.independent_lock import verify,digest,stamp,WORK,OUT
from scripts.independent_select import eligible

SOURCE = WORK/"source/mix.wav"


def audit_seal():
    seal=read(OUT/"sealed.json")
    assert verify()==seal["freeze"]
    assert all(digest(OUT/name)==sha for name,sha in seal["files"].items())
    assert digest(OUT/"scan.json")==seal["scan"]
    assert digest(WORK/"meeting/doc.json")==read(OUT/"scan.json")["scan_sha256"]
    assert digest(SOURCE)==read(OUT/"scan.json")["source"]["audio"]["sha256_output"]
    proof=read(OUT/"selection-proof.json")
    selection=seal["selection"]
    assert selection["selected"]==proof["recorded"]<seal["exported"]
    assert proof["selection"]==selection and digest(WORK/"selection.json")==proof["selection_sha"]
    assert digest(WORK/selection["reference"])==proof["sha256"]==selection["sha256"]
    assert all(read(OUT/(p+"-check.json"))["ok"] for p in ("before","after"))
    return selection


def totals(labels,info):
    scores=evaluate(labels,info)
    assert not scores["blocked_closeup_s"] and not scores["cut_gap_s"]
    rare=[p for p in scores["rare_seats"] if p!=info["blocked"] and 0<scores["turns"][p]<=2]
    assert rare and scores["chain"]["total"]>=2 and scores["reaction_total"]>=2
    rows=[r for r in labels["exclusive"] if r["agent"] in rare]
    scores["eligible_rare"]=dict(seats=rare,
        recognized=recognition(rows,info["speakers"]),shown=recognition(rows,info["timeline"]),
        interrupted=recognition(rows,info["interrupted"]))
    # Interpret the last piece of an incomplete gesture separately from missed actions.
    score_tail=[]
    for e in scores["reaction_events"]:
        spans=[s for s in info["timeline"] if s["agent"]==e["agent"] and intersection(s,e)>0]
        tail=max((s["end"] for s in spans),default=None)
        score_tail.append(dict(agent=e["agent"],start=e["start"],end=e["end"],
                               continuous=e["complete"],missing_end_s=None if not spans
                               else round(max(0.,e["end"]-tail),3)))
    scores["tails"]=score_tail
    return scores


def grade(check=False):
    selection=audit_seal()
    labels=read(WORK/selection["reference"])
    assert eligible(labels)==selection["blocked"] and labels["duration"]==selection["seconds"]
    assert labels["meeting"]==selection["meeting"] and labels["camera"]==selection["camera"]
    data=dict(labels=labels,fps=30,blind=True)
    def publish(name,obj):
        if check:
            assert read(OUT/name)==json.loads(json.dumps(obj))
        else:
            write(OUT/name,obj)
    publish("labels.json",labels)
    for phase in ("before","after"):
        info=read(OUT/(phase+".json"))
        assert info["blocked"]==selection["blocked"]
        metrics=totals(labels,info)
        print(phase,{k:metrics[k] for k in ("speaker","matched_pct","eligible_rare","brief_hits",
              "brief_total","full_reactions","padded_reactions","reaction_total","interrupted","cuts")},flush=True)
        publish(phase+"-scores.json",metrics)
        data[phase]=dict(scores=metrics,**{k:info[k] for k in ("timeline","blocked","speakers")})
    js="window.DIALOGUE="+json.dumps(data,ensure_ascii=False,allow_nan=False)+";\n"
    cuts,diff=moments(data)
    if check:
        assert (OUT/"stats.js").read_text("utf8")==js
        assert read(OUT/"evaluation.json")["differences_s"]==diff
        assert read(OUT/"evaluation.json")["highlights"]==cuts
    else:
        (OUT/"stats.js").write_text(js,encoding="utf8")
        write(OUT/"evaluation.json",dict(scored=stamp(),highlights=cuts,differences_s=diff,
                          labels_sha256=digest(WORK/selection["reference"])))
    print("Preview ranges",cuts,"camera differences (s)",diff,flush=True)
    return data,cuts,diff


def validate(cuts,difference):
    # Decode the original mono 16 kHz recording with the same reference conversion
    # used in the existing evaluator. Keep WAV demuxing local to this exact file.
    with patch.object(engine,"_FORMATS","wav"),vt._pcm(SOURCE) as stream:
        ref=stream.read()
    assert len(ref)==96*vt.RATE*vt.SAMPLE_BYTES
    report=dict(reference=SOURCE.relative_to(WORK.parents[2]).as_posix(),missing=[])
    sizes,frames={},{}
    # Compare every output frame of the split screen, including both sides
    # of brief cuts. No left/right-order claim if the source cuts are identical.
    for name in ("before","after","comparison","highlights"):
        path=OUT/(name+".mp4")
        brief=name=="highlights"
        count=900 if brief else 2880
        info,values=vt.decode(path,count,range(count) if not brief else (),sizes)
        if not brief:
            frames[name]=values
            sizes[name]=(info["width"],info["height"])
        sps=vt.RATE*vt.SAMPLE_BYTES
        sound=b"".join(ref[round(a*sps):round(b*sps)] for a,b in cuts) if brief else ref
        assert len(sound)==count*sps//30
        with vt._pcm(path) as stream:
            audio=vt.compare_audio(BytesIO(sound),stream,count*vt.RATE//30)
        info["original_audio"]=audio
        info["ok"] &= audio["ok"]
        if name=="comparison":
            panels=vt.verify_panels(frames,range(count))
            panels["sample_step_frames"]=1
            if difference==0 and panels["distinct_pairs"]==0:
                panels["order_observable"]=False
                panels["note"]="Both source cuts use the same camera throughout. No left/right order test possible."
                panels["ok"]=panels["checked_pairs"]==2880 and panels["mismatches"]==0
            info["panels"]=panels
            info["ok"] &= panels["ok"]
        if brief:
            info["original_audio"]["source_intervals"]=cuts
            info["ok"] &= (info["width"],info["height"])==(1280,720)
        info["sha256"]=digest(path)
        report[name]=info
        print(name,info["ok"],info["decoded_frames"],audio["status"],info.get("panels",""),flush=True)
    report["ok"]=all(report[k]["ok"] for k in ("before","after","comparison","highlights"))
    write(OUT/"validation.json",report)
    assert report["ok"]


if __name__=="__main__":
    cv2.setNumThreads(1)
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data,cuts,difference=grade(args.check)
    if not args.check:
        source=read(WORK/"meeting/source.json")
        turn_compare.render(OUT,data,source,False)
        turn_compare.highlights(source["credit"],cuts,OUT)
    validate(cuts,difference)
