"""Build a separate post-score preview. Never change the sealed edit or automatic highlights."""
from pathlib import Path
import shutil
import tempfile

import cv2

from scripts.blind_online import ROOT, FOLDER
from scripts.blind_lock import verify, digest, WORK
from scripts.turn_meeting import read, write
from scripts.turn_compare import highlights
from scripts.verify_turns import decode, highlight_audio, signature

RANGES = [(15, 25), (33, 39), (46, 52), (82, 90)]


def main():
    cv2.setNumThreads(1)
    seal = read(ROOT/"sealed.json")
    assert verify() == seal["freeze"]
    assert all(digest(ROOT/f) == h for f,h in seal["files"].items())
    assert digest(FOLDER/"reference.json") == read(ROOT/"evaluation.json")["labels_sha256"]
    for folder in (ROOT, ROOT/"detail"):
        assert read(folder/"validation.json")["ok"]
        assert all(read(folder/(s+"-check.json"))["ok"] for s in ("before","after"))
    dest = ROOT/"detail"
    src = dest/"comparison.mp4"
    frames = [n for a,b in RANGES for n in range(a*30,b*30)]
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        work = Path(tmp)
        shutil.copyfile(src,work/"comparison.mp4")
        highlights(seal["source"]["credit"]+" / post-score review excerpts from same-camera conform",RANGES,work)
        movie = work/"highlights.mp4"
        check, actual = decode(movie,len(frames),set(range(len(frames))),{})
        assert check["ok"] and len(actual)==900
        audio = highlight_audio(movie,FOLDER/"raw/A.mp4",len(frames),RANGES)
        assert audio["ok"]
        cap = cv2.VideoCapture(str(src),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
        errors = []
        try:
            for n in range(frames[-1]+1):
                assert cap.grab()
                if n == frames[len(errors)]:
                    ok,frame = cap.retrieve()
                    assert ok
                    errors.append(float(cv2.absdiff(signature(frame),actual[len(errors)]).mean()))
        finally:
            cap.release()
        assert len(errors)==len(frames) and max(errors)<5.
        meta = dict(source=digest(src),sha256=digest(movie),ranges=RANGES,video=check,
                    source_frames_verified=len(errors),max_mae=round(max(errors),3),audio=audio)
        shutil.copyfile(movie,dest/"review.mp4")
        write(dest/"review-check.json",meta)
        print(meta)


if __name__=="__main__":
    main()
