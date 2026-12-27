"""Select by challenge coverage only. Never import an editing algorithm."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from datetime import datetime
import io
import json
import sys
from zipfile import ZipFile

from scripts.blind_lock import WORK, RULE, verify
from scripts.score_turns import score

SRC = WORK.parent/"dialogue/refs"
sys.path.insert(0,str(SRC.resolve()))
import fetch_ref
from reaction_labels import reaction_times


def turns(labels):
    runs = []
    for e in labels["exclusive"]:
        if not runs or runs[-1][0]["agent"]!=e["agent"]:
            runs.append([])
        runs[-1].append(e)
    return runs


def consecutive(labels,brief):
    keys = {(b["start"],b["agent"]) for b in brief}
    runs = turns(labels)
    result = set()
    for a,b in zip(runs,runs[1:]):
        if b[0]["start"] - a[-1]["end"] > 2.00001:
            continue
        pair = {(part[0]["start"],part[0]["agent"]) for part in (a,b)}
        if pair <= keys:
            result.update(pair)
    return sorted(result)


def draw():
    lock = verify()
    path = WORK/"selection.json"
    if path.exists():
        return json.loads(path.read_text("utf8"))
    refs = WORK/"refs"
    refs.mkdir(exist_ok=True)
    index = json.loads((SRC/"cameras.json").read_text("utf8"))
    with ZipFile(fetch_ref.dir_file) as z:
        files = set(z.namelist())
    eligible = []
    # No eligible Edinburgh prefix on the first pass. Expand only the site,
    # retaining the hash, original selection rule and all eligibility cutoffs.
    fallback = WORK/"site_extension.json"
    if not fallback.exists():
        fallback.write_text(json.dumps(dict(time=datetime.now().astimezone().isoformat(),
                           reason="No eligible annotated ES prefix; extend to IS then TS",
                           original_lock=lock),indent=2),"utf8")
    for m in sorted(index):
        if not m.startswith(("IS","TS")) or m[:-1] in RULE["excluded_series"]:
            continue
        if set(index[m])!=set("ABCD") or {v["camera"] for v in index[m].values()}!={f"Closeup{i}" for i in range(1,5)}:
            continue
        heads = [f"headGesture/{m}.{c}.head.xml" for c in "ABCD"]
        heads = [n for n in heads if n in files]
        if not heads:
            continue
        words = [f"words/{m}.{c}.words.xml" for c in "ABCD"]
        if not set(words)<=files:
            continue
        with redirect_stdout(io.StringIO()), ThreadPoolExecutor(3) as pool:
            list(pool.map(fetch_ref.read,words+heads))
        data = reaction_times(m,0,RULE["seconds"])
        data.update(meeting=m,fps=25,annotation="AMI manual 1.6.2")
        solo = data["solo"]
        rare = any(0 < n <= .15*sum(solo.values()) for p,n in solo.items() if p!="A")
        if not rare or sum(s>0 for s in solo.values()) < 3:
            continue
        # A neutral empty plan counts eligible gestures without testing a cut.
        counts = score(data,dict(timeline=[],blocked="A"))
        if counts["brief_total"]<2 or counts["reaction_total"]<1:
            continue
        record = refs/(m+".json")
        record.write_text(json.dumps(data,indent=2),"utf8")
        eligible.append(m)
        if consecutive(data,counts["brief"]):
            eligible = [m]
            break
        if len(eligible)>=6:
            break
    if not eligible:
        raise RuntimeError("No eligible labelled excerpt")
    m = eligible[0]
    result = dict(meeting=m,seconds=RULE["seconds"],camera={k:v["camera"] for k,v in index[m].items()},
                  selected=datetime.now().astimezone().isoformat(timespec="seconds"),freeze=lock)
    path.write_text(json.dumps(result,indent=2),"utf8")
    return result


if __name__=="__main__":
    print(draw(),flush=True)
