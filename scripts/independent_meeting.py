"""Analyse an independent four-camera meeting once, then seal both unmasked cuts."""
import argparse
import time
from unittest.mock import patch

import cv2
from algorithms.detection.faces import FaceIndex
from backend import projects
from scripts import turn_meeting as tm
from scripts.independent_lock import verify, digest, director, stamp, WORK, OUT, RULE

FOLDER = WORK/"meeting"
SRC = WORK/"source"


def wait(path):
    deadline = time.monotonic()+7200
    while not path.is_file():
        if time.monotonic() > deadline:
            raise TimeoutError(path)
        time.sleep(2)
    return tm.read(path)


def scan(selection):
    (FOLDER/"raw").mkdir(exist_ok=True,parents=True)
    mid = selection["meeting"]
    duration = RULE["seconds"]
    credit = (f"AMI Meeting Corpus / {mid} / https://groups.inf.ed.ac.uk/ami/corpus/ "
              f"/ CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ / "
              f"independent close-ups, {selection['start']} to {selection['end']} s, scaled and "
              "re-edited with the original shared headset mix")
    tm.write(FOLDER/"source.json",dict(duration=duration,credit=credit))
    doc = projects.make(FOLDER.name,"四路独立机位会议盲测")
    first = selection["blocked"]
    sources = [(f"v{i}",s+".mp4","main" if s==first else "alt","raw/"+s+".mp4")
               for i,s in enumerate(first+"ABCD".replace(first,""),1)]
    analyze = projects.analyze
    times = {}
    t0 = time.monotonic()
    last = -1
    def report(rate,message):
        nonlocal last
        if rate-last>.045 or rate>.998:
            print(stamp(),round(rate,3),message,flush=True)
            last = rate
    def prepare(path,*args,**kwargs):
        seat = path.stem
        name = selection["camera"][seat]
        print(stamp(),"waiting",seat,name,flush=True)
        for stream,ext in ((name,".avi"),("mix",".wav")):
            marker = wait(SRC/(stream+".json"))
            assert marker["seconds"]==duration and mid in marker["source"]
            assert digest(SRC/(stream+ext))==marker["sha256_output"]
        tm.encode(["-threads","2","-i",str(SRC/(name+".avi")),"-i",str(SRC/"mix.wav")],
                  ["-map","0:v","-map","1:a","-vf",
                   "scale=528:432:flags=lanczos,setsar=1,settb=1/25,setpts=N,fps=25"],
                  path,duration)
        start = time.monotonic()
        result = analyze(path,*args,**kwargs)
        times[seat] = round(time.monotonic()-start,2)
        print(stamp(),"analysis",seat,times[seat],flush=True)
        return result
    with patch.object(projects,"analyze",prepare):
        projects.ingest(doc,sources,FOLDER,FaceIndex(FOLDER),report)
    proof = wait(SRC/"verified.json")
    assert proof["ok"] and proof["meeting"]==mid
    assert len({v["sha256_output"] for v in proof["video"]})==4
    assert proof["interval_seconds"]==[selection["start"],selection["end"]]
    tm.write(FOLDER/"doc.json",doc)
    tm.write(OUT/"scan.json",dict(wall_including_transfer_s=round(time.monotonic()-t0,2),
                                scan_s=times,sync=doc["sync_reports"],finished=stamp(),
                                source=proof,scan_sha256=digest(FOLDER/"doc.json"),
                                raw={p.name:digest(p) for p in (FOLDER/"raw").glob("*.mp4")}))
    print(stamp(),"scan done",doc["sync_reports"],flush=True)


def run(check=False):
    cv2.setNumThreads(2)
    lock=verify()
    selection=wait(WORK/"selection.json")
    assert selection["freeze"]==lock and selection["seconds"]==RULE["seconds"]
    assert selection["selected"]>tm.read(OUT/"freeze.json")["locked"]
    assert selection==wait(OUT/"selection-proof.json")["selection"]
    tm.WORK,tm.FOLDER,tm.OUT = WORK,FOLDER,OUT
    if not (FOLDER/"doc.json").exists():
        if check:
            raise FileNotFoundError("scan required")
        scan(selection)
    record=tm.read(OUT/"scan.json")
    assert digest(FOLDER/"doc.json")==record["scan_sha256"]
    assert len(record["raw"])==4 and all(digest(FOLDER/"raw"/p)==v for p,v in record["raw"].items())
    assert verify()==lock
    for phase in ("before","after"):
        print(stamp(),phase,flush=True)
        with director(phase):
            tm.run(phase,verify=check or (OUT/(phase+".json")).exists())
        assert tm.read(OUT/(phase+"-check.json"))["ok"]
        assert tm.read(OUT/(phase+".json"))["blocked"]==selection["blocked"]
    assert verify()==lock
    hashes = {p.name:digest(p) for phase in ("before","after")
              for p in (OUT/(phase+".mp4"),OUT/(phase+".json"))}
    seal=OUT/"sealed.json"
    if seal.exists():
        assert tm.read(seal)["files"]==hashes
    else:
        tm.write(seal,dict(selection=selection,freeze=lock,exported=stamp(),files=hashes,
                           scan=digest(OUT/"scan.json"),runner=digest(WORK.parents[2]/"scripts/independent_meeting.py")))
    print("Both cuts sealed",stamp(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    run(parser.parse_args().verify)
