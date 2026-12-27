"""Freeze both directors, inference dependencies, selection and scoring before discovery."""
from contextlib import contextmanager
from datetime import datetime
from hashlib import sha256
from importlib.util import spec_from_file_location, module_from_spec
import json
from pathlib import Path
import shutil
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT/"cache/temp/independent"
OUT = ROOT/"data/output/independent-stress"
LOCK = OUT/"freeze.json"
RULE = dict(seconds=96, cameras="four distinct AMI Closeup files, shared Mix-Headset",
            rare="at most 2 independent turns AND 0 < solo time <= 15% of all solo speech, not blocked",
            replies="2 or more consecutive, unblocked 0.20 to 2 second replies with gaps <=2 seconds",
            reactions="at least 2 complete listener annotations in source, measure both coverage and .2s margins",
            ordering="start 0..296 step 8, then ES/IS/TS, then meeting id, first eligible blocked seat A-D",
            selection="first eligible recording with all 5 streams available, log any transfer failures",
            scoring="original 96s, no mask or time edits, no overrides, hold out 3.2s lip intervals separately")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def signature():
    files = [p for d in ("algorithms","backend","configs") for p in (ROOT/d).rglob("*.py")]
    files += [p for p in (ROOT/"models").rglob("*") if p.suffix.lower() in
              {".onnx",".bin",".pt",".pth",".param"}]
    files += [ROOT/"scripts"/(f+".py") for f in ("independent_lock","independent_select",
              "blind_select","blind_compare","score_turns","judge_dialogue","turn_meeting","dialogue_meeting")]
    files += [WORK.parent/"dialogue/refs/words.py"]
    files += [p for d in ("baseline","frozen") for p in (WORK/d).glob("*.py")]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)}


def verify():
    data = json.loads(LOCK.read_text("utf8"))
    if data["files"]!=signature() or data["protocol"]!=RULE:
        raise ValueError("Frozen source, reference rules or models have changed")
    return digest(LOCK)


@contextmanager
def director(phase):
    from algorithms.optimization import dialogue
    from scripts import turn_meeting as tm
    if phase=="after":
        yield
        return
    assert phase=="before"
    def load(name):
        spec = spec_from_file_location("algorithms.optimization._prior_"+name,WORK/"baseline"/(name+".py"))
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    prior = load("dialogue")
    prior.dialogue_reactions = load("dialogue_reactions")
    for path in (WORK/"baseline").glob("dialogue_*.py"):
        if path.name != "dialogue_reactions.py":
            assert digest(path)==digest(ROOT/"algorithms/optimization"/path.name)
    with patch.object(dialogue,"direct",prior.direct),patch.object(tm,"dialogue",prior):
        yield


def freeze():
    if not LOCK.exists():
        for name in ("candidates.json","selection.json","source","meeting","refs"):
            if (WORK/name).exists():
                raise ValueError("Cannot freeze after discovery")
        (WORK/"frozen").mkdir(exist_ok=True)
        for path in (ROOT/"algorithms/optimization").glob("dialogue*.py"):
            shutil.copyfile(path,WORK/"frozen"/path.name)
        snapshot=signature()
        with LOCK.open("x",encoding="utf8") as f:
            json.dump(dict(locked=stamp(),protocol=RULE,files=snapshot),f,indent=2)
        print(len(snapshot),"files")
    print(verify())


if __name__=="__main__":
    freeze()
