"""Evaluate prior development cases, separated from the new meeting."""
from contextlib import redirect_stdout, ExitStack
import io
from unittest.mock import patch
import argparse
import cv2
import numpy as np

from scripts import turn_meeting as tm
from scripts.independent_lock import WORK, OUT, director
from scripts.score_turns import score, recognition

CASES = (("online","blind/online","blind-stress/online"),("ami","turns/session","turn-stress"),
         ("panel","dialogue/meeting","dialogue-stress"),("de","turns/studio","turn-stress/studio"))


def evaluate(cached=False):
    result = {}
    for name,path,source in CASES:
        folder = WORK.parent/path
        labels = tm.read(OUT.parent/source/"labels.json")
        tm.WORK = folder.parent
        result[name] = {}
        with ExitStack() as stack:
            if cached:
                cues = np.load(WORK/(name+".npz"))
                signals = tm.read(WORK/(name+"-signals.json"))
                stack.enter_context(patch.object(tm.dialogue.dialogue_signal,"extract",return_value=signals))
                stack.enter_context(patch.object(tm.dialogue.dialogue_turns,"affinities",return_value=cues["similarity"]))
            for phase in ("before","after"):
                doc=tm.load("seat",folder)
                with director(phase), redirect_stdout(io.StringIO()):
                    _,info=tm.edit(doc)
                    hold = tm.interrupted(doc)
                values=score(labels,info)
                values["interrupted"] = recognition(labels["exclusive"],hold)
                result[name][phase]=values
                assert not values["cut_gap_s"] and not values["blocked_closeup_s"]
                print(name,phase,[values[k]["pct"] for k in ("speaker","interrupted")],
                      [v["pct"] for v in values["each_speaker"].values()],
                      [values[k] for k in ("matched_pct","full_reactions","padded_reactions",
                                           "brief_hits","inside_turn","cuts")],flush=True)
    tm.write((WORK/"fast.json" if cached else OUT/"development.json"),result)


if __name__=="__main__":
    cv2.setNumThreads(2)
    parser=argparse.ArgumentParser()
    parser.add_argument("--cached",action="store_true")
    evaluate(parser.parse_args().cached)
