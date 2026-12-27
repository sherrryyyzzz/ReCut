"""Freeze the pre-existing director, candidate, reference protocol and both runners."""
from contextlib import contextmanager
import json
import shutil
from unittest.mock import patch

from scripts import voice_lock as previous
from scripts.independent_lock import ROOT, digest, stamp

WORK = ROOT / "cache/temp/cues"
OUT = ROOT / "data/output/cues-stress/blind"
LOCK = OUT / "freeze.json"
RULE = dict(
    seconds=96, baseline="e9701cc69ff144beec5c6f2c01b1a418de2c2f82",
    development="IS1001d [24,120), withdraw A",
    exclusion="independent_select.EXCLUDED plus IS1001 and IS1008; remove returning people",
    input="four AMI Closeups and Mix-Headset, four solo speakers, complete cached timing annotations",
    rank=["consecutive brief replies including a <=15% solo speaker and >=2 responses",
          "consecutive brief replies and >=1 response", ">=2 brief replies and >=1 response",
          ">=1 response", "four solo speakers"],
    sequence="adjacent eligible 0.2-2s turns with <=2s between them",
    order="best tier per meeting ID; level, start 0..296 step 8, ES/IS/TS, ID, first eligible seat A-D",
    choice="first available five-stream set, no inspection of predictions or results",
    cut="shared ingest, withdrawn feed in neither cut, no masks, time edits or manual overrides",
    score="score_turns and blind_compare after sealing; timing by cues_metrics; 3.2s lip ablation separate",
)


def files():
    with patch.object(previous, "WORK", WORK):
        table = previous.files()
    for name in ("cues_source", "cues_lock", "cues_trial", "cues_metrics", "voice_compare",
                 "turn_compare", "independent_compare", "independent_audit", "verify_turns",
                 "check_screening", "blind_lock"):
        rel = "scripts/" + name + ".py"
        table[rel] = digest(ROOT / rel)
    return table


def verify():
    state = json.loads(LOCK.read_text("utf8"))
    if state["protocol"] != RULE or state["files"] != files():
        raise ValueError("Trial code, weights, scoring or selector changed")
    return digest(LOCK)


@contextmanager
def director(phase):
    with patch.object(previous, "WORK", WORK), previous.director(phase):
        yield


def freeze():
    if not LOCK.exists():
        prior = json.loads((OUT.parents[1] / "voice-stress/blind/freeze.json").read_text("utf8"))
        base = WORK / "baseline"
        base.mkdir(parents=True, exist_ok=True)
        old = {k.split("/")[-1]: v for k, v in prior["files"].items()
               if k.startswith("algorithms/optimization/dialogue")}
        for name, expected in old.items():
            if not (base / name).exists():
                shutil.copyfile(WORK.parent / "voice/frozen" / name, base / name)
            if digest(base / name) != expected:
                raise ValueError("Incorrect prior director: " + name)
        if set(p.name for p in base.glob("*.py")) != set(old):
            raise ValueError("Unexpected baseline modules")
        for name in ("candidates.json", "pending.json", "selection.json", "source", "meeting", "refs"):
            if (WORK / name).exists():
                raise ValueError("Freeze must precede held-out discovery")
        OUT.mkdir(exist_ok=True, parents=True)
        (WORK / "frozen").mkdir(exist_ok=True)
        for path in (ROOT / "algorithms/optimization").glob("dialogue*.py"):
            shutil.copyfile(path, WORK / "frozen" / path.name)
        manifest = files()
        with LOCK.open("x", encoding="utf8", newline="\n") as fp:
            json.dump(dict(locked=stamp(), protocol=RULE, files=manifest), fp, indent=2)
    print(verify())


if __name__ == "__main__":
    freeze()
