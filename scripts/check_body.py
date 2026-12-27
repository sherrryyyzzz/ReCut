"""Offline smoke tests with user-provided research data. See docs/全身追踪与重识别.md.

Use --review to open an optional disposable project on port 8766. No changes to
the workbench database. Test code runs in the bundled interpreter only.
"""
from configs import local
from pathlib import Path
import argparse
import tempfile
import numpy as np
import cv2
from algorithms.detection.body_models import BodyModels
from algorithms.detection.reid import BodyIndex
from algorithms.detection.faces import FaceIndex

FIXTURES = local.CACHE / "temp" / "bodycheck"


def ward(model):
    descriptors = []
    for person in range(1, 9):
        row = []
        for view in (1, 2, 3):
            filename = FIXTURES / f"{person:04d}{view:04d}0001.png"
            if not filename.is_file():
                raise FileNotFoundError(filename)
            image = cv2.imread(str(filename))
            row.append(model.embed(image, [0, 0, 1, 1]))
        descriptors.append(row)
    v = np.array(descriptors)
    for i in (1, 2):
        score = v[:,0] @ v[:,i].T
        print(f"WARD 1 -> {i+1}, top-1", int((score.argmax(axis=1)==np.arange(8)).sum()), "/ 8",
              "same-id scores", score.diagonal().round(3))


def epfl(model, use_faces, review=False):
    # Redirect the DB before importing any backend module.
    from backend import projects
    folder = local.PROJECTS / ("1111111111111111" if use_faces else "2222222222222222")
    doc = projects.make(folder.name, "EPFL 双机位 · " + ("联合识别" if use_faces else "仅全身"))
    sources = [("v1","EPFL C0","main",str(FIXTURES / "epfl-6p-c0.avi")),
               ("v2","EPFL C1","alt",str(FIXTURES / "epfl-6p-c1.avi"))]
    bodies = BodyIndex(folder, model)
    projects.ingest(doc, sources, folder, FaceIndex(folder) if use_faces else None,
                    lambda *_:None, bodies=bodies)
    # Pixel positions from published ground-plane annotations and calibration.
    # Grid positions are approximate foot centres. The tracker never sees them.
    truth = [[[(143,166),(169,108)],[(195,210),(118,120)],[(216,250),(62,137)]],
             [[(211,183),(82,170)],[(264,159),(101,210)],[(298,153),(141,262)]]]
    if len(doc["shots"]) != 2:
        raise RuntimeError("请检查片段长度与切镜结果")
    matches = []
    for shot, frames in zip(doc["shots"], truth):
        predictions = []
        for t, positions in enumerate(frames):
            labels = []
            for x, y in positions:
                choices = []
                for b in shot.get("bodies",[]):
                    path = b["path"]
                    if not any(lo <= t < hi for lo,hi in path["support"]):
                        continue
                    at, u, v, w, h = min(path["points"], key=lambda row:abs(t-row[0]))
                    distance = np.hypot(x - 360*(u+w/2), y - 288*(v+h))
                    if abs(at-t) < .14 and distance <= 38:
                        choices.append((distance, b["person"]))
                labels.append(min(choices)[1] if choices else "-")
            predictions.append(labels)
        matches.append(predictions)
    print(doc["name"], "estimated IDs at 0,1,2s", matches)
    links = [b for s in doc["shots"] for b in s.get("bodies",[]) if b.get("cross")]
    print("cross-camera links", [(b["person"],b["method"],b["similarity"]) for b in links])
    # The two people have similar clothing. Check confirmed IDs and
    # unconfirmed candidate ranking separately, never count a hold as a link.
    for t in (1,2):
        a,b = matches[0][t],matches[1][t]
        if "-" in a+b or len(set(a)) != 2 or len(set(b)) != 2:
            raise RuntimeError(f"{t}s 有标注人物漏检或混淆")
        if use_faces:
            if a != b:
                raise RuntimeError(f"{t}s 联合识别的跨机位编号不一致")
        else:
            for first, second in zip(a,b):
                track = next(x for x in links if x["person"] == first)
                if (first == second or track["method"] != "review" or not track.get("uniform")
                        or track["choices"][0]["candidate"] != second):
                    raise RuntimeError(f"{t}s 仅全身时应保留独立编号且首选对应标注人物")
    print("confirmed cross-camera identities" if use_faces else "body-only candidates held for review", 2)
    original = doc["settings"]
    pid = matches[0][1][0]
    # Give both shots one event only for the exclusion check.
    doc["settings"] = dict(original, blocked=[pid], edits={
        s["id"]:{"event":"测试事件"} for s in doc["shots"]})
    if projects.decisions(doc)[1][0]["action"] != "skip":
        raise RuntimeError("另一机位也出现受限人物时应跳过")
    doc["settings"] = original
    if review:
        projects.save(doc, create=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review",action="store_true")
    parser.add_argument("--epfl-only",action="store_true")
    args=parser.parse_args()
    cv2.setNumThreads(2)
    with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as tmp:
        local.DATA=Path(tmp)
        local.PROJECTS=local.DATA/"projects"
        local.OUT=local.DATA/"output"
        local.SAMPLES=local.DATA/"samples"
        for directory in (local.PROJECTS,local.OUT,local.SAMPLES):
            directory.mkdir()
        local.PORT=8766
        from backend import projects
        projects.setup_db()
        models=BodyModels()
        if not args.epfl_only:
            ward(models)
        epfl(models,False,args.review)
        epfl(models,True,args.review)
        if args.review:
            import uvicorn
            print("Temporary workbench at http://127.0.0.1:8766/  Ctrl+C to close")
            uvicorn.run("backend.app:app",host="127.0.0.1",port=8766,access_log=False,log_level="warning")


if __name__ == "__main__":
    main()
