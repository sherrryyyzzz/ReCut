"""Post-grade viewing aid. Left is a permitted camera, right is the untouched blind cut."""
from pathlib import Path
import tempfile
from unittest.mock import patch

import cv2

from scripts import independent_review as review
from scripts.voice_compare import audit
from scripts.voice_lock import WORK, OUT, digest
from scripts.turn_meeting import read

SECTIONS = [
    (5,14,"C","01    短接话漏拍","9.28 秒 C 席接话，系统判为 B，画面仍在 D 席。"),
    (54,63,"B","02    完整反应","58.48 秒 B 席点头，两版都保留了完整动作。"),
    (63,72,"B","03    反应漏拍","66.28 秒 B 席再次点头。成片留在 D 席。"),
    (87,96,"D","04    入镜偏晚","91.84 秒 D 席开始点头，镜头晚到 0.16 秒。"),
]


def main():
    cv2.setNumThreads(1)
    root,base,src,labels,_=audit(False)
    assert root==OUT and base==WORK and labels["meeting"]=="IS1001d"
    assert read(root/"after.json")["blocked"]=="A" and all(r[2]!="A" for r in SECTIONS)
    assert read(root/"evaluation.json")["differences_s"]==0
    assert digest(OUT/"before.mp4")==digest(OUT/"after.mp4")
    original=review.subprocess.run
    with tempfile.TemporaryDirectory(dir=WORK) as tmp, patch.multiple(
            review,WORK=WORK,OUT=OUT,SOURCE=src/"mix.wav",SECTIONS=SECTIONS):
        folder=Path(tmp)
        def display_case(*args,**kw):
            # Reuse the validated panel geometry with this recording's own heading.
            if "-filter_complex_script" in args[0]:
                path=folder/"line2.txt"
                assert path.read_text("utf8").startswith(("IS1008d","IS1001d"))
                path.write_text("IS1001d    ·    保留原声    ·    避开 A 席",encoding="utf8")
            return original(*args,**kw)
        with patch.object(review.subprocess,"run",display_case):
            review.build(folder)
        review.validate()


if __name__=="__main__":
    main()
