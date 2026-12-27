"""Replay five older meetings with both frozen directors, without writing back to an input."""
from contextlib import redirect_stdout
from io import StringIO

import cv2

from scripts.cues_lock import WORK, OUT, director, digest, verify, stamp
from scripts.blind_compare import evaluate, moments
from scripts import turn_meeting as tm


CASES = (
    ("turns/session", "turn-stress"),
    ("turns/studio", "turn-stress/studio"),
    ("dialogue/meeting", "dialogue-stress"),
    ("independent/meeting", "independent-stress"),
    ("blind/online", "blind-stress/online"),
)


def replay(source, ref):
    folder = WORK.parent / source
    tm.WORK, tm.FOLDER = folder.parent, folder
    inputs = [folder / "doc.json", *sorted((folder / "proxy").glob("*.mp4"))]
    hashes = [digest(p) for p in inputs]
    assert len(hashes) == 5
    results = {}
    for phase in ("before", "after"):
        with director(phase), redirect_stdout(StringIO()):
            doc = tm.load("seat", folder)
            _, plan = tm.edit(doc)
            plan["interrupted"] = tm.interrupted(doc)
            assert not any(r["agent"] == plan["blocked"] for r in plan["timeline"])
            results[phase] = plan
    assert [digest(p) for p in inputs] == hashes
    label_path = OUT.parents[1] / ref / "labels.json"
    labels = tm.read(label_path)
    summary = dict(scan=hashes[0], labels=digest(label_path))
    for key, plan in results.items():
        scores = evaluate(labels, plan)
        plan["scores"] = scores
        assert not scores["blocked_closeup_s"] and not scores["cut_gap_s"]
        summary[key] = dict(speaker=scores["speaker"]["pct"], framing=scores["matched_pct"],
                            short=[scores["brief_hits"], scores["brief_total"]],
                            chain=[scores["chain"]["hits"], scores["chain"]["total"]],
                            full=[scores["full_reactions"], scores["reaction_total"]],
                            context=scores["padded_reactions"], interrupted=scores["interrupted"]["pct"],
                            cuts=scores["cuts"], mid=scores["inside_turn"], under2=scores["runs_under_2s"])
    _, summary["different_seconds"] = moments(dict(results, labels=labels))
    return summary


if __name__ == "__main__":
    cv2.setNumThreads(1)
    lock = verify()
    report = dict(freeze=lock, started=stamp(), meetings={})
    for name, labels in CASES:
        outcome = replay(name, labels)
        report["meetings"][labels] = outcome
        print(stamp(), name, outcome["before"], outcome["after"], flush=True)
    assert verify() == lock
    report["finished"] = stamp()
    tm.write(OUT.parent / "regression.json", report)
