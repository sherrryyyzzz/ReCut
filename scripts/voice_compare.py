"""Post-seal scoring and synchronized old/new review. No planner is altered."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import cv2

from scripts import turn_compare, independent_compare as checks, voice_source
from scripts.blind_compare import evaluate, moments
from scripts.independent_audit import verify_annotation_files
from scripts.score_turns import recognition, intersection
from scripts.turn_meeting import read,write
from scripts.voice_trial import DEV,PRIOR
from scripts.voice_lock import digest,stamp,verify,OUT,WORK,ROOT


def audit(dev):
    root=OUT.parent/"development" if dev else OUT
    base=WORK/"development" if dev else WORK
    source=(DEV if dev else WORK)/"source"
    seal=read(root/"sealed.json")
    assert verify()==seal["freeze"]
    assert seal["runner"]==digest(ROOT/"scripts/voice_trial.py")
    assert all(digest(root/name)==h for name,h in seal["files"].items())
    assert seal["scan"]==digest(root/"scan.json")
    sel=seal["selection"]
    scan=read(root/"scan.json")
    assert scan["scan_sha256"]==digest(base/"meeting/doc.json")
    assert all(digest(base/"meeting/raw"/n)==h for n,h in scan["raw"].items())
    assert scan["source"]==read(source/"verified.json")
    assert scan["source"]["audio"]["sha256_output"]==digest(source/"mix.wav")
    for video in scan["source"]["video"]:
        assert video["sha256_output"]==digest(source/(video["name"]+".avi"))
    assert all(read(root/(p+"-check.json"))["ok"] for p in ("before","after"))
    if not dev:
        proof=read(OUT/"selection-proof.json")
        assert proof["recorded"]==sel["selected"]<seal["exported"]
        assert read(WORK/"selection.json")==proof["selection"]==sel==read(WORK/"pending.json")
        assert proof["selection_sha"]==digest(WORK/"selection.json")
        assert proof["sha256"]==sel["sha256"]
        assert read(OUT/"candidate-proof.json")["sha256"]==digest(WORK/"candidates.json")
        assert proof["acquisition_sha"]==digest(WORK/"acquisition.jsonl")
    ref=(DEV if dev else WORK)/sel["reference"]
    assert digest(ref)==sel["sha256"]
    annotations=verify_annotation_files(sel["meeting"])
    labels=read(ref)
    assert labels["meeting"]==sel["meeting"] and labels["duration"]==96
    assert labels["camera"]==sel["camera"]
    if dev:
        assert labels==read(PRIOR/"labels.json")
    else:
        assert voice_source.eligible(labels)==sel["blocked"]
    return root,base,source,labels,annotations


def grade(dev, check=False):
    root,base,source,labels,annotations=audit(dev)
    def record(name,data):
        if check:
            assert read(root/name)==json.loads(json.dumps(data)),name
        else:
            write(root/name,data)
    record("labels.json",labels)
    data=dict(labels=labels,fps=30,blind=not dev)
    for phase in ("before","after"):
        info=read(root/(phase+".json"))
        scores=evaluate(labels,info)
        assert not scores["blocked_closeup_s"] and not scores["cut_gap_s"]
        scores["seat_interrupted"]={}
        scores["misassigned"]={}
        for seat in "ABCD":
            refs=[r for r in labels["exclusive"] if r["agent"]==seat]
            scores["seat_interrupted"][seat]=recognition(refs,info["interrupted"])
            scores["misassigned"][seat]={c:round(sum(intersection(r,v) for r in refs
                for v in info["speakers"] if v["agent"]==c),3) for c in "ABCD" if c!=seat}
        record(phase+"-scores.json",scores)
        data[phase]=dict(scores=scores,**{k:info[k] for k in ("timeline","blocked","speakers")})
        print(phase,{k:scores[k] for k in ("speaker","matched_pct","each_speaker",
              "brief_hits","brief_total","full_reactions","padded_reactions","reaction_total",
              "interrupted","cuts","inside_turn")},flush=True)
    assert data["before"]["blocked"]==data["after"]["blocked"]==read(root/"sealed.json")["selection"]["blocked"]
    cuts,diff=moments(data)
    js="window.DIALOGUE="+json.dumps(data,ensure_ascii=False,allow_nan=False)+";\n"
    evidence=dict(development=dev,highlights=cuts,differences_s=diff,annotations=annotations,
                  seal_sha256=digest(root/"sealed.json"))
    if check:
        assert (root/"stats.js").read_text("utf8")==js
        saved=read(root/"evaluation.json")
        assert all(saved[k]==v for k,v in evidence.items())
    else:
        (root/"stats.js").write_text(js,encoding="utf8")
        write(root/"evaluation.json",dict(scored=stamp(),**evidence))
    print("Highlights",cuts,"camera difference",diff,flush=True)
    return root,base,source,data,cuts,diff


def run(dev=False, check=False):
    cv2.setNumThreads(1)
    root,base,source,data,cuts,diff=grade(dev,check)
    meta=read(base/"meeting/source.json")
    if not check:
        graph=turn_compare.graph
        def titles(folder,*args):
            filters=graph(folder,*args)
            title=("调优回放   /   口型与听众反应" if dev else "四机位盲测   /   发言与听众反应")
            for path in folder.glob("item*.txt"):
                label=path.read_text("utf8")
                if label.startswith(("四机位盲测","四机位会议")):
                    path.write_text(title,encoding="utf8")
                elif label.startswith("口型信号缺失测试"):
                    path.write_text("此片参与调优   ·   共用原始混音   ·   标注仅供对照",encoding="utf8")
            return filters
        with patch.object(turn_compare,"graph",titles):
            turn_compare.render(root,data,meta,False)
        turn_compare.highlights(meta["credit"],cuts,root)
    with patch.multiple(checks,SOURCE=source/"mix.wav",OUT=root):
        checks.validate(cuts,diff)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--development",action="store_true")
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    run(args.development,args.check)
