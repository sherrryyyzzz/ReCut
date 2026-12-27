"""Two comparable runs per recording. No reference labels are read until sealing."""
import argparse
import shutil
from unittest.mock import patch

import cv2

from scripts import turn_meeting as tm, independent_meeting as ingest
from scripts.voice_lock import WORK,OUT,ROOT,verify,digest,stamp,director,RULE

DEV=WORK.parent/"independent"
PRIOR=OUT.parents[1]/"independent-stress"


def inputs(dev,lock):
    if dev:
        base=WORK/"development"
        folder=base/"meeting"
        root=OUT.parent/"development"
        root.mkdir(exist_ok=True,parents=True)
        selection=tm.read(DEV/"selection.json")
        assert selection["meeting"]=="IS1008d" and selection["blocked"]=="B"
        for sub in ("raw","proxy"):
            (folder/sub).mkdir(exist_ok=True,parents=True)
            for p in (DEV/"meeting"/sub).glob("*.mp4"):
                if not (folder/sub/p.name).exists():
                    shutil.copyfile(p,folder/sub/p.name)
                assert digest(p)==digest(folder/sub/p.name)
        for name in ("doc.json","source.json"):
            shutil.copyfile(DEV/"meeting"/name,folder/name)
        shutil.copyfile(PRIOR/"scan.json",root/"scan.json")
    else:
        base,folder,root=WORK,WORK/"meeting",OUT
        selection=tm.read(WORK/"pending.json")
        assert selection["freeze"]==lock and selection["seconds"]==RULE["seconds"]
        assert selection["selected"]>=tm.read(OUT/"freeze.json")["locked"]
        if not (folder/"doc.json").exists():
            with patch.multiple(ingest,FOLDER=folder,WORK=WORK,OUT=OUT,SRC=WORK/"source",RULE=RULE):
                ingest.scan(selection)
        assert selection==ingest.wait(OUT/"selection-proof.json")["selection"]==tm.read(WORK/"selection.json")
    scan=tm.read(root/"scan.json")
    assert digest(folder/"doc.json")==scan["scan_sha256"]
    assert len(scan["raw"])==4 and all(digest(folder/"raw"/p)==h for p,h in scan["raw"].items())
    assert scan["source"]["meeting"]==selection["meeting"]
    tm.WORK,tm.FOLDER,tm.OUT=base,folder,root
    return root,selection


def export(dev=False,check=False):
    cv2.setNumThreads(2)
    lock=verify()
    root,selection=inputs(dev,lock)
    assert verify()==lock
    for phase in ("before","after"):
        print(stamp(),phase,flush=True)
        with director(phase):
            tm.run(phase,verify=check or (root/(phase+".json")).exists())
        assert tm.read(root/(phase+"-check.json"))["ok"]
        result=tm.read(root/(phase+".json"))
        assert result["blocked"]==selection["blocked"]
        if dev and phase=="before":
            earlier=tm.read(PRIOR/"after.json")
            assert all(result[k]==earlier[k] for k in ("speakers","timeline","interrupted","plan"))
        assert verify()==lock
    hashes={p.name:digest(p) for phase in ("before","after")
            for p in (root/(phase+".mp4"),root/(phase+".json"))}
    seal=root/"sealed.json"
    if seal.exists():
        assert tm.read(seal)["files"]==hashes
    else:
        tm.write(seal,dict(selection=selection,freeze=lock,exported=stamp(),files=hashes,
                           scan=digest(root/"scan.json"),runner=digest(ROOT/"scripts/voice_trial.py")))
    print("Sealed",stamp(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--development",action="store_true")
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    export(args.development,args.verify)
