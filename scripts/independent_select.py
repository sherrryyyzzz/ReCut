"""Select independent AMI cameras by reference annotations only, after freeze.

Read either the official manual 1.6.2 ZIP or extracted XML files. No network,
video, planner or rendered output participates in eligibility or ordering.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from scripts.blind_select import SRC, consecutive, turns
from scripts.score_turns import short_turns, score
from reaction_labels import words


EXCLUDED = {"ES2002", "ES2003", "ES2008", "IN1002", "IS1000", "EN2001", "IS1009"}
SITES = ("ES", "IS", "TS")
SEATS = "ABCD"
SECONDS = 96


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, data):
    raw = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if path.exists() and path.read_text("utf8") == raw:
        return
    with path.open("x", encoding="utf8", newline="\n") as f:
        f.write(raw)


def read(path):
    return json.loads(path.read_text("utf8"))


def meetings(root):
    """Remove whole series and individuals who appeared under another meeting ID."""
    entries = {m.get("observation"): m for m in root.findall("meeting") if m.get("observation")}
    old = {s.get("global_name") for name, m in entries.items() if name[:6] in EXCLUDED
           for s in m.findall("speaker") if s.get("global_name")}
    result = {}
    for name, m in entries.items():
        if not re.fullmatch(r"(ES|IS|TS)[0-9]{4}[a-d]", name) or name[:6] in EXCLUDED:
            continue
        speakers = m.findall("speaker")
        ids = {s.get("global_name") for s in speakers}
        if len(speakers) != 4 or len(ids) != 4 or not all(ids) or old & ids:
            continue
        cams = {s.get("nxt_agent"):s.get("camera") for s in speakers}
        if set(cams) != set(SEATS) or set(cams.values()) != {f"Closeup{i}" for i in range(1,5)}:
            continue
        result[name] = ({p:{"camera":cams[p]} for p in SEATS}, float(m.get("duration") or 0))
    return result


def _tracks(load, meeting, stop):
    """Retain timings and head movements, never spoken text or participant names."""
    spans, events = {}, []
    for seat in SEATS:
        tree = load(f"words/{meeting}.{seat}.words.xml")
        if tree is None:
            return None
        spans[seat] = []
        for w in tree:
            if not w.get("starttime") or not w.get("endtime"):
                continue
            a, b = float(w.get("starttime")), float(w.get("endtime"))
            if b <= a or a >= stop:
                continue
            if w.tag=="w" and not w.get("punc"):
                x, y = round(100*a), round(100*b)
                if x < y:
                    spans[seat].append((x, y))
            elif w.tag=="vocalsound" and w.get("type")=="laugh":
                events.append((a,b,seat,"laugh",None))
        spans[seat].sort()
        heads = load(f"headGesture/{meeting}.{seat}.head.xml")
        if heads is None:
            continue
        for h in heads:
            if not h.get("starttime") or not h.get("endtime"):
                continue
            a, b = float(h.get("starttime")), float(h.get("endtime"))
            if a < b and a < stop and h.get("type") not in (None,"unspecified"):
                events.append((a,b,seat,h.get("type"),h.get("form")))
    if not any(e[4] for e in events):
        return None
    return spans,sorted(events,key=lambda e:e[0])


def excerpt(meeting, agents, tracks, start):
    end = start+SECONDS
    spans,events = tracks
    ref = words.evaluate(agents,spans,start,end)
    ref.update(meeting=meeting,fps=25,source_start=start,source_end=end,
               annotation="AMI manual 1.6.2",gestures=[],head_known=[],offscreen=[],
               focus=[],focus_known=[],laughs=[])
    for a,b,p,kind,form in events:
        if a>=end or b<=start:
            continue
        mark = dict(agent=p,start=round(max(start,a)-start,3),end=round(min(end,b)-start,3))
        if mark["start"]>=mark["end"]:
            continue
        if kind=="off_camera":
            ref["offscreen"].append(mark)
        elif kind=="laugh":
            ref["laughs"].append(mark)
        else:
            ref["head_known"].append(mark)
            # A gesture cut by an excerpt boundary cannot be a complete reaction.
            if form and kind!="no_comm_head" and start<=a and b<=end:
                ref["gestures"].append(dict(mark,kind=kind,form=form))
    return ref


def eligible(ref):
    """Return the first possible excluded seat, with no information from a cut."""
    solo = ref["solo"]
    if any(solo[p]<=0 for p in SEATS) or len(ref["gestures"])<2:
        return None
    counts = Counter(t[0]["agent"] for t in turns(ref))
    rare = {p for p in SEATS if 0 < counts[p] <= 2 and solo[p]<=.15*sum(solo.values())+1.e-8}
    if not rare:
        return None
    for blocked in SEATS:
        if not rare-{blocked}:
            continue
        brief = [t[0] for t in short_turns(ref,blocked)]
        if len(consecutive(ref,brief))<2:
            continue
        if score(ref,dict(timeline=[],blocked=blocked))["reaction_total"]>=2:
            return blocked
    return None


def _search(load, meeting, start, stop, limit):
    entries = meetings(load("corpusResources/meetings.xml"))
    names = sorted((m for m in entries if not meeting or m==meeting),
                   key=lambda m:(SITES.index(m[:2]),m))
    pending = {}
    n = 0
    for offset in range(start,stop+1,8):
        for name in names:
            agents,duration = entries[name]
            if duration and offset+SECONDS>duration:
                continue
            if name not in pending:
                pending[name] = _tracks(load,name,stop+SECONDS)
            if pending[name] is None:
                continue
            ref = excerpt(name,agents,pending[name],offset)
            blocked = eligible(ref)
            if blocked is not None:
                yield ref,blocked
                pending[name] = None
                n += 1
                if n>=limit:
                    return


def draw(limit=8, meeting=None, start=0, stop=300, archive=None):
    from scripts.independent_lock import verify, WORK, OUT
    lock = verify()
    if limit<1 or start<0 or stop<start:
        raise ValueError("Invalid candidate limit or start interval")
    if (WORK/"selection.json").exists():
        raise ValueError("Already selected")
    refs = WORK/"refs"
    refs.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    result = []
    with (ZipFile(archive) if archive else nullcontext()) as source:
        def load(path):
            if source is not None:
                try:
                    return ET.fromstring(source.read(path))
                except KeyError:
                    return None
            file = SRC/Path(path).name
            return ET.parse(file).getroot() if file.exists() else None
        for data,blocked in _search(load,meeting,start,stop,limit):
            m,at = data["meeting"],data["origin"]
            record = refs/f"{m}-{at}.json"
            save(record,data)
            result.append(dict(meeting=m,start=at,end=at+SECONDS,seconds=SECONDS,
                               blocked=blocked,camera=data["camera"],freeze=lock,
                               reference=record.relative_to(WORK).as_posix(),sha256=digest(record)))
    if not result:
        raise ValueError("No eligible meeting in supplied annotation set and interval")
    path = WORK/"candidates.json"
    save(path,result)
    proof = OUT/"candidate-proof.json"
    if not proof.exists():
        save(proof,dict(freeze=lock,recorded=stamp(),sha256=digest(path),selector=digest(Path(__file__)),
                        archive=digest(Path(archive)) if archive else None,site_order=SITES,
                        excluded=sorted(EXCLUDED),start=start,stop=stop,step=8,meeting=meeting,limit=limit))
    return result


def choose(rank=1):
    from scripts.independent_lock import verify, WORK, OUT
    lock = verify()
    path = WORK/"candidates.json"
    proof = read(OUT/"candidate-proof.json")
    if (proof["freeze"]!=lock or proof["sha256"]!=digest(path)
            or proof["selector"]!=digest(Path(__file__))):
        raise ValueError("Candidate list or selector changed")
    candidates = read(path)
    if not 1<=rank<=len(candidates):
        raise ValueError("Rank is one-based")
    selection = candidates[rank-1]
    if selection["freeze"]!=lock or digest(WORK/selection["reference"])!=selection["sha256"]:
        raise ValueError("Reference or algorithm changed")
    target = WORK/"selection.json"
    selected = dict(selection,selected=stamp(),rank=rank)
    if target.exists():
        existing = read(target)
        if existing!=dict(selected,selected=existing["selected"]):
            raise ValueError("A different candidate was already chosen")
        selected = existing
    save(target,selected)
    save(OUT/"selection-proof.json",dict(selection=selected,selection_sha=digest(target),
         recorded=selected["selected"],freeze=lock,sha256=selected["sha256"],selector=proof["selector"]))
    return selected


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meeting")
    parser.add_argument("--limit",type=int,default=8)
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--stop",type=int,default=300,help="Last allowed excerpt start, inclusive")
    parser.add_argument("--zip",type=Path,dest="archive")
    parser.add_argument("--choose",type=int,help="Seal one candidate by rank, starting at 1")
    args = vars(parser.parse_args())
    rank = args.pop("choose")
    print(json.dumps(choose(rank) if rank is not None else draw(**args),indent=2))
