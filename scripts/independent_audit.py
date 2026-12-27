"""Reproduce the sealed runs and audit available mouth tracks separately from the ablation."""
from contextlib import redirect_stdout
import io
from unittest.mock import patch
from xml.etree import ElementTree
from zipfile import ZipFile
from zlib import crc32
from pathlib import Path

import cv2

from scripts import independent_meeting as meeting, turn_meeting as tm
from scripts.independent_lock import digest, OUT, WORK, director
from scripts.independent_compare import audit_seal,grade
from scripts.score_turns import masked_reference, recognition
from scripts.independent_select import SRC


def verify_annotation_files(key):
    base=SRC.parent.parent/"amicheck/central.zip"
    files=["corpusResources/meetings.xml"]+[f"{kind}/{key}.{s}.{tail}.xml" for s in "ABCD"
                      for kind,tail in (("words","words"),("headGesture","head"))]
    result={}
    with ZipFile(base) as manifest:
        for entry in files:
            if entry not in manifest.namelist():
                continue
            path=SRC/Path(entry).name
            data=path.read_bytes()
            assert crc32(data)==manifest.getinfo(entry).CRC
            result[entry]=digest(path)
    assert len(result)>=6
    return result


def run():
    selection=audit_seal()
    annotations=verify_annotation_files(selection["meeting"])
    assert digest(WORK/"candidates.json")==tm.read(OUT/"candidate-proof.json")["sha256"]
    assert digest(WORK.parents[2]/"scripts/independent_meeting.py")==tm.read(OUT/"sealed.json")["runner"]
    # Re-run the two frozen planners from the same raw input, strictly before
    # consulting the word intervals. Score only the existing availability grid.
    tm.WORK,tm.FOLDER,tm.OUT=WORK,meeting.FOLDER,OUT
    scan=tm.read(OUT/"scan.json")
    assert len(scan["raw"])==4 and all(digest(meeting.FOLDER/"raw"/n)==h for n,h in scan["raw"].items())
    for v in scan["source"]["video"]:
        assert digest(meeting.SRC/(v["name"]+".avi"))==v["sha256_output"]
    available={}
    for phase in ("before","after"):
        doc=tm.load("seat",meeting.FOLDER)
        cams={v["id"]:Path(v["source"]).stem for v in doc["videos"]}
        with director(phase),redirect_stdout(io.StringIO()):
            base=tm.dialogue._samples
            def capture(group,signals):
                for row in base(group,signals):
                    _,_,a,b,t,evidence,main=row
                    mark={cams[k]:v[2] for k,v in evidence.items()}
                    mark[selection["blocked"]]=main[2]
                    key=(round(t,6),round(t+b-a,6))
                    assert available.setdefault(key,mark)==mark
                    yield row
            with patch.object(tm.dialogue,"_samples",capture):
                _,info=tm.edit(doc)
            info["interrupted"]=tm.interrupted(doc)
        archived=tm.read(OUT/(phase+".json"))
        assert all(info[key]==archived[key] for key in ("plan","timeline","speakers","interrupted","blocked"))
    data,_,_=grade(check=True)
    labels=data["labels"]
    result=dict(reproduced=True,annotations=annotations,windows=len(available),
                note="Confidence below 0.25 on the labeled speaker's available camera. Not a visual occlusion label.")
    for name,levels in (("weak",lambda x:x<.25),("absent",lambda x:x==0.),
                        ("ineligible",lambda x:x is None)):
        intervals=[dict(start=a,end=b,agent=seat) for (a,b),confidence in sorted(available.items())
                   for seat in "ABCD" if (seat not in confidence if name=="ineligible" else
                                           seat in confidence and levels(confidence[seat]))]
        sliced=masked_reference(labels["exclusive"],intervals)
        result[name]={s:recognition(sliced,data[s]["speakers"]) for s in ("before","after")}
    tm.write(OUT/"audit.json",result)
    print("replay OK",result["weak"],result["absent"])


if __name__=="__main__":
    cv2.setNumThreads(2)
    run()
