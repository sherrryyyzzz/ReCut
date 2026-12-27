"""Run an intentional missed-label experiment in an isolated, disposable project."""
from configs import local
from pathlib import Path
import tempfile
import argparse

import cv2
from algorithms.detection.reid import BodyIndex
from algorithms.detection.faces import FaceIndex
from algorithms.detection.body_models import BodyModels


def run(review):
    cv2.setNumThreads(2)
    source=local.CACHE/"temp"/"auditcheck"
    with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as work:
        local.DATA=Path(work)
        local.PROJECTS=local.DATA/"projects"
        local.OUT=local.DATA/"output"
        local.SAMPLES=local.DATA/"samples"
        for directory in (local.PROJECTS,local.OUT,local.SAMPLES):
            directory.mkdir()
        local.PORT=8766
        from backend import projects, privacy
        projects.setup_db()
        if (source/"epfl-match-c3.avi").exists() and (source/"epfl-match-c1.avi").exists():
            sport=projects.make("4444444444444444","相似服装实验 · 仅供研究")
            sp=local.PROJECTS/sport["id"]
            angles=[(f"v{i}",f"球场机位 {i}","main" if i==3 else "alt",
                     str(source/f"epfl-match-c{i}.avi")) for i in (3,1)]
            projects.ingest(sport,angles,sp,FaceIndex(sp),lambda *_:None,bodies=BodyIndex(sp,BodyModels()))
            tracks=[b for s in sport["shots"] for b in s.get("bodies",[])]
            multiple=[b for b in tracks if len(b.get("choices",[]))>1]
            print("basketball tracks, multiple candidates",len(tracks),len(multiple))
            if multiple:
                sport["settings"]["blocked"]=[multiple[0]["choices"][-1]["candidate"]]
                print("multiple",multiple[0]["id"],multiple[0]["choices"])
            projects.save(sport,create=True)
        doc=projects.make("3333333333333333","漏标复检实验 · 仅供研究")
        folder=local.PROJECTS/doc["id"]
        sources=[(f"v{i+1}",f"EPFL 机位 {i}","main" if i==0 else "alt",
                  str(source/f"epfl-6p-c{i}.avi")) for i in (0,1)]
        from tests.test_video import sample
        control=sample(local.DATA/"control.mp4",[((16,64,95),25)],size=(360,288))
        sources.insert(1,("control","无人物对照","main",str(control)))
        projects.ingest(doc,sources,folder,FaceIndex(folder),lambda *_:None,bodies=BodyIndex(folder,BodyModels()))
        left=doc["shots"][0]
        print("tracks",[(t["id"],t["person"],t["method"],t.get("uniform")) for s in doc["shots"] for t in s.get("bodies",[])])
        # Deliberately corrupt only the disposable project's shot labels.
        # This checks whether the final-pixel pass can catch a planning miss.
        who=next(b["person"] for b in left["bodies"] if b["start"]==0 and b["end"]>2)
        doc["settings"]["blocked"]=[who]
        doc["settings"]["edits"][left["id"]]={"people":[]}
        projects.save(doc,create=True)
        report=privacy.render(doc,"mute",False,False,None,False,[],lambda *_:None)
        summary=report["audit"]
        print("result",who,summary["status"],summary["frames"],summary["checked"],summary["coverage"])
        print("events",[(e["pid"],e["count"],e["start"],e["end"],e["kind"],e["reason"]) for e in summary["events"]])
        assert "filename" not in report and summary["status"]=="findings" and summary["checked"]==120
        assert [(e["pid"],e["count"],e["start_frame"],e["last"]) for e in summary["events"]]==[(who,90,0,89)]
        assert not list(local.OUT.glob("*.mp4"))
        if review:
            import uvicorn
            print("Temporary workbench at http://127.0.0.1:8766/")
            uvicorn.run("backend.app:app",host="127.0.0.1",port=8766,access_log=False,log_level="warning")
        else:
            doc["settings"]["edits"][left["id"]]["people"]=[who]
            projects.save(doc)
            assert privacy.latest(doc) is None
            clean=privacy.render(doc,"mute",False,False,None,False,[],lambda *_:None)
            assert clean["audit"]["status"]=="no_match" and clean["audit"]["checked"]==30
            again=privacy.rescan(doc,clean["filename"],lambda *_:None)
            assert again["audit"]==clean["audit"]
            print("corrected export and rescan",again["audit"]["status"],again["audit"]["checked"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--review",action="store_true")
    run(parser.parse_args().review)
