"""Development only. Offline ablations of the frozen cut, never used in selection."""
from contextlib import ExitStack,redirect_stdout
import io
from unittest.mock import patch
import cv2

from algorithms.optimization import dialogue as current
from scripts import turn_meeting as tm
from scripts.voice_compare import audit
from scripts.voice_lock import verify, director
from scripts.blind_compare import evaluate
from scripts.score_turns import intersection


def run():
    cv2.setNumThreads(2)
    lock=verify()
    root,base,_,labels,_=audit(True)
    tm.WORK,tm.FOLDER=base,base/"meeting"
    with director("before"):
        old=tm.dialogue
    result={}
    for key in ("old","guard_only","shadow_only","voice_and_shadow","all"):
        with ExitStack() as stack:
            if key=="old":
                stack.enter_context(director("before"))
            if key=="guard_only":
                stack.enter_context(patch.object(current,"dialogue_signal",old.dialogue_signal))
                stack.enter_context(patch.object(current,"dialogue_fallback",old.dialogue_fallback))
            if key=="shadow_only":
                stack.enter_context(patch.object(current,"dialogue_memory",old.dialogue_memory))
                stack.enter_context(patch.object(current,"dialogue_fallback",old.dialogue_fallback))
            if key not in ("all","old"):
                stack.enter_context(patch.object(current,"dialogue_pacing",old.dialogue_pacing))
                stack.enter_context(patch.object(current.dialogue_reactions,"gestures",return_value={}))
            doc=tm.load("seat",tm.FOLDER)
            with redirect_stdout(io.StringIO()):
                _,info=tm.edit(doc)
            if key in ("old","all"):
                prior=tm.read(root/("before.json" if key=="old" else "after.json"))
                assert all(info[k]==prior[k] for k in ("speakers","timeline","plan"))
            info["interrupted"]=[]
            s=evaluate(labels,info)
            wrong=sum(intersection(a,b) for a in labels["exclusive"] if a["agent"]=="A"
                      for b in info["speakers"] if b["agent"]=="D")
            result[key]=dict(speaker=s["speaker"],framing=s["matched_pct"],complete=s["full_reactions"],
                             changes=s["cuts"],midturn=s["inside_turn"],A_to_D=round(wrong,3))
            print(key,result[key],flush=True)
    assert lock==verify()
    tm.write(root/"attribution.json",result)


if __name__=="__main__":
    run()
