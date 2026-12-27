"""Run the two pairs through the same export, validation and seal checks as the prior experiment."""
import argparse
from contextlib import contextmanager
import shutil
from unittest.mock import patch

from scripts import cues_source, voice_trial as trial, voice_compare as compare
from scripts import turn_meeting as tm
from scripts.cues_lock import WORK, OUT, RULE, director, digest, verify
from scripts.cues_metrics import summarize

DEV = WORK.parent / "voice"
PRIOR = OUT.parents[1] / "voice-stress/blind"
_original_inputs = trial.inputs


def inputs(dev, lock):
    if not dev:
        return _original_inputs(False, lock)
    base = WORK / "development"
    folder = base / "meeting"
    root = OUT.parent / "development"
    root.mkdir(exist_ok=True, parents=True)
    selection = tm.read(DEV / "selection.json")
    assert selection["meeting"] == "IS1001d" and selection["blocked"] == "A"
    assert selection["freeze"] == digest(PRIOR / "freeze.json")
    for sub in ("raw", "proxy"):
        (folder / sub).mkdir(exist_ok=True, parents=True)
        for path in (DEV / "meeting" / sub).glob("*.mp4"):
            target = folder / sub / path.name
            if not target.exists():
                shutil.copyfile(path, target)
            assert digest(path) == digest(target)
    for name in ("doc.json", "source.json"):
        shutil.copyfile(DEV / "meeting" / name, folder / name)
    shutil.copyfile(PRIOR / "scan.json", root / "scan.json")
    scan = tm.read(root / "scan.json")
    assert digest(folder / "doc.json") == scan["scan_sha256"]
    assert len(scan["raw"]) == 4 and all(digest(folder / "raw" / k) == v for k, v in scan["raw"].items())
    tm.WORK, tm.FOLDER, tm.OUT = base, folder, root
    return root, selection


@contextmanager
def session():
    with patch.multiple(trial, WORK=WORK, OUT=OUT, DEV=DEV, PRIOR=PRIOR, verify=verify,
                        director=director, inputs=inputs, RULE=RULE), patch.multiple(
            compare, WORK=WORK, OUT=OUT, DEV=DEV, PRIOR=PRIOR, verify=verify, voice_source=cues_source):
        yield


def run(dev, step, check):
    lock = verify()
    root = OUT.parent / "development" if dev else OUT
    with session():
        if step in ("export", "both"):
            trial.export(dev, check)
        if step in ("grade", "both"):
            compare.run(dev, check)
            summarize(root, check)
    assert verify() == lock


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--step", choices=("export", "grade", "both"), default="both")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    run(args.development, args.step, args.check)
