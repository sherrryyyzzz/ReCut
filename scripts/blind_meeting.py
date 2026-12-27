"""Run the two locked versions on one scan. This process never opens the answer key."""
import argparse
from contextlib import contextmanager
from datetime import datetime
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import time
from unittest.mock import patch

import cv2

from algorithms.detection.faces import FaceIndex
from algorithms.optimization import dialogue
from backend import projects
from scripts import turn_meeting as tm
from scripts.blind_lock import digest, verify, OUT, WORK, RULE

FOLDER = WORK/"meeting"
SRC = WORK/"source"


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def wait(path):
    start = time.monotonic()
    while not path.is_file():
        if time.monotonic()-start > 3600:
            raise TimeoutError(path.name)
        time.sleep(3)
    return tm.read(path)


def scan(selection):
    """Start measuring the first camera while the others are being verified."""
    folder = FOLDER
    (folder/"raw").mkdir(exist_ok=True,parents=True)
    mid = selection["meeting"]
    duration = RULE["seconds"]
    credit = (f"AMI Meeting Corpus / {mid} / https://groups.inf.ed.ac.uk/ami/corpus/ "
              "/ https://creativecommons.org/licenses/by/4.0/ / excerpt, scaled and re-edited, original mix")
    tm.write(folder/"source.json",dict(duration=duration,credit=credit))
    doc = projects.make(folder.name,"四路会议盲测")
    sources = [(f"v{i}",s+".mp4","main" if s=="A" else "alt","raw/"+s+".mp4")
               for i,s in enumerate("ABCD",1)]
    analyze = projects.analyze
    times = {}
    t0 = time.monotonic()
    last = -1
    def report(rate,message):
        nonlocal last
        if rate-last>.049 or rate>.998:
            print(now(),round(rate,3),message,flush=True)
            last = rate
    def prepare(path,*args,**kwargs):
        seat = path.stem
        name = selection["camera"][seat]
        print(now(),"waiting",seat,name,flush=True)
        for stream,ext in ((name,".avi"),("mix",".wav")):
            marker = wait(SRC/(stream+".json"))
            assert marker["seconds"]==duration and mid in marker["source"]
            assert digest(SRC/(stream+ext))==marker["sha256_output"]
        tm.encode(["-threads","2","-i",str(SRC/(name+".avi")),"-i",str(SRC/"mix.wav")],
                  ["-map","0:v","-map","1:a","-vf","scale=528:432:flags=lanczos,setsar=1,settb=1/25,setpts=N,fps=25"],
                  path,duration)
        start = time.monotonic()
        result = analyze(path,*args,**kwargs)
        times[seat] = round(time.monotonic()-start,2)
        print(now(),"analysis",seat,times[seat],flush=True)
        return result
    with patch.object(projects,"analyze",prepare):
        projects.ingest(doc,sources,folder,FaceIndex(folder),report)
    proof = wait(SRC/"verified.json")
    assert proof["ok"] and proof["meeting"]==mid
    tm.write(folder/"doc.json",doc)
    tm.write(OUT/"scan.json",dict(wall_including_transfer_s=round(time.monotonic()-t0,2),
                                scan_s=times, sync=doc["sync_reports"],finished=now(),
                                source=proof,scan_sha256=digest(folder/"doc.json")))
    print(now(),"scan done",doc["sync_reports"],flush=True)


@contextmanager
def director(phase):
    if phase=="after":
        yield
        return
    # Only the entry module changed among the five pre-existing sources.
    # Load the archived entry with its original relative imports.
    for p in (WORK/"baseline").glob("dialogue_*.py"):
        assert digest(p)==digest(WORK/"frozen"/p.name)
    spec = spec_from_file_location("algorithms.optimization._previous_dialogue",
                                   WORK/"baseline/dialogue.py")
    previous = module_from_spec(spec)
    spec.loader.exec_module(previous)
    with patch.object(dialogue,"direct",previous.direct),patch.object(tm,"dialogue",previous):
        yield


def run(check_only=False):
    cv2.setNumThreads(2)
    lock = verify()
    selection = wait(WORK/"selection.json")
    assert selection["freeze"]==lock and selection["seconds"]==RULE["seconds"]
    assert selection["selected"]>tm.read(OUT/"freeze.json")["locked"]
    tm.WORK,tm.FOLDER,tm.OUT = WORK,FOLDER,OUT
    if not (FOLDER/"doc.json").exists():
        if check_only:
            raise FileNotFoundError("Scan required")
        scan(selection)
    assert digest(FOLDER/"doc.json")==tm.read(OUT/"scan.json")["scan_sha256"]
    assert verify()==lock
    for phase in ("before","after"):
        print(now(),phase,flush=True)
        with director(phase):
            tm.run(phase,verify=check_only or (OUT/(phase+"-check.json")).is_file())
        assert tm.read(OUT/(phase+"-check.json"))["ok"]
    assert verify()==lock
    hashes = {p.name:digest(p) for phase in ("before","after")
              for p in (OUT/(phase+".mp4"),OUT/(phase+".json"))}
    seal = OUT/"sealed.json"
    if seal.exists():
        assert tm.read(seal)["files"]==hashes
    else:
        tm.write(seal,dict(selection=selection,site=tm.read(WORK/"site_extension.json"),
                         freeze=lock,exported=now(),files=hashes))
    print("Both cuts sealed",now(),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    run(parser.parse_args().verify)
