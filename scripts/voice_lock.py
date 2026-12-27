"""Reproducible paired comparison with an independently frozen baseline."""
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
import json
import shutil
from unittest.mock import patch

from scripts.independent_lock import ROOT, digest, stamp

WORK = ROOT/"cache/temp/voice"
OUT = ROOT/"data/output/voice-stress/blind"
LOCK = OUT/"freeze.json"
RULE = dict(seconds=96, development="IS1008d [48,144), block B",
            exclusion="independent_select.EXCLUDED plus IS1008, whole series and returning people",
            source="four distinct AMI closeups and common Mix-Headset, all four speak solo",
            order="prefer >=2 nonblocked gestures, earliest start 0..296 step 8, ES/IS/TS, id, first feasible seat",
            choice="first complete available streams in candidate order, no viewing or scoring to choose",
            test="no masks, cuts in time or overrides, same feed withdrawn in both versions",
            score="solo time, framing, gesture completion, separate 3.2 second rotating four-fold lip suppression")


def files():
    paths = [p for d in ("algorithms","backend","configs") for p in (ROOT/d).rglob("*.py")]
    paths += [p for p in (ROOT/"models").rglob("*") if p.suffix.lower() in
              {".onnx",".bin",".pt",".pth",".param",".xml"}]
    paths += [ROOT/"scripts"/(name+".py") for name in (
        "independent_lock","independent_select","independent_meeting","independent_media",
        "blind_source","blind_select","blind_compare","score_turns","judge_dialogue",
        "turn_meeting","dialogue_meeting","voice_lock","voice_trial","voice_source")]
    paths += [p for p in (ROOT/"scripts").glob("voice_fetch*.py")]
    paths += [WORK.parent/"dialogue/refs"/name for name in ("words.py","reaction_labels.py")]
    paths += [p for d in ("baseline","frozen") for p in (WORK/d).glob("*.py")]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(paths)}


def verify():
    lock=json.loads(LOCK.read_text("utf8"))
    if lock["protocol"]!=RULE or lock["files"]!=files():
        raise ValueError("Implementation, weights, reference rules or selection changed")
    return digest(LOCK)


@contextmanager
def director(phase):
    from algorithms.optimization import dialogue
    from scripts import turn_meeting as tm
    if phase=="after":
        yield
        return
    if phase!="before":
        raise ValueError(phase)
    # Bind all side modules too. The baseline never imports the new recognizer.
    modules={}
    for path in sorted((WORK/"baseline").glob("dialogue*.py")):
        spec=spec_from_file_location("algorithms.optimization._before_"+path.stem,path)
        mod=module_from_spec(spec)
        spec.loader.exec_module(mod)
        modules[path.stem]=mod
    for mod in modules.values():
        for name,other in modules.items():
            if hasattr(mod,name):
                setattr(mod,name,other)
    prior=modules["dialogue"]
    with patch.object(dialogue,"direct",prior.direct), patch.object(tm,"dialogue",prior):
        yield


def freeze():
    if not LOCK.exists():
        old=json.loads((OUT.parents[1]/"independent-stress/freeze.json").read_text("utf8"))
        for p in (WORK/"baseline").glob("*.py"):
            assert digest(p)==old["files"]["algorithms/optimization/"+p.name]
        for item in ("candidates.json","selection.json","source","meeting","refs"):
            if (WORK/item).exists():
                raise ValueError("Discovery must follow freeze")
        OUT.mkdir(exist_ok=True,parents=True)
        (WORK/"frozen").mkdir(exist_ok=True)
        for path in (ROOT/"algorithms/optimization").glob("dialogue*.py"):
            shutil.copyfile(path,WORK/"frozen"/path.name)
        table=files()
        with LOCK.open("x",encoding="utf8") as f:
            json.dump(dict(locked=stamp(),protocol=RULE,files=table),f,indent=2)
    print(verify())


if __name__=="__main__":
    freeze()
