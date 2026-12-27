"""Lock both edit policies before drawing an unseen meeting, and verify every run."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT/"cache/temp/blind"
OUT = ROOT/"data/output/blind-stress"
LOCK = OUT/"freeze.json"
RULE = dict(seconds=96, blocked="A", voice="mixed only", resolution="528x432 from 352x288",
            coverage="all original time, unmasked, no manual camera overrides",
            rare="0 < solo seconds <= 15% of all solo seconds",
            brief="0.2 to 2 s between changes of speaker, >= half on camera",
            chain="two or more successive short turns, gap <= 2 s",
            complete="single shot covers the whole listener gesture",
            margin_seconds=.2, sampling="first qualifying unseen Edinburgh scenario, first 96 s",
            excluded_series=["ES2002","ES2003","ES2008","IN1002","IS1000","EN2001"],
            criteria="3+ speaking seats, 1+ eligible rare seat, 2+ eligible short replies, "
                     "1+ eligible listener gesture; prefer adjacent brief replies in first 6 matches. "
                     "Use official metadata only, never inspect a render to select a meeting.",
            source_failure="log failures and advance in the same order only if media incomplete")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def signature():
    paths = [file for folder in ("algorithms","backend","configs")
             for file in (ROOT/folder).rglob("*.py")]
    paths += [ROOT/"scripts"/name for name in ("score_turns.py","judge_dialogue.py","blind_lock.py")]
    paths += [file for file in (ROOT/"models").rglob("*")
              if file.suffix.lower() in {".onnx",".bin",".param",".pt",".pth"}]
    paths += [file for folder in ("baseline","frozen") for file in (WORK/folder).glob("*.py")]
    return {path.relative_to(ROOT).as_posix():digest(path) for path in sorted(paths)}


def verify():
    data = json.loads(LOCK.read_text("utf8"))
    if data["files"] != signature() or data["protocol"] != RULE:
        raise ValueError("Frozen algorithm, scoring or selection protocol changed")
    return digest(LOCK)


if __name__=="__main__":
    if not LOCK.exists():
        if (WORK/"source").exists() or (WORK/"selection.json").exists():
            raise ValueError("This run must be locked before meeting selection")
        (WORK/"frozen").mkdir(exist_ok=True)
        for p in (ROOT/"algorithms/optimization").glob("dialogue*.py"):
            shutil.copyfile(p, WORK/"frozen"/p.name)
        records = signature()
        with LOCK.open("x",encoding="utf8") as f:
            json.dump(dict(locked=datetime.now().astimezone().isoformat(timespec="seconds"),
                           protocol=RULE,files=records), f,indent=2)
        print("Locked",len(records),"files")
    print(verify())
