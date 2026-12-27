"""Offline OCR tests using fabricated text only."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from algorithms.video import engine
from algorithms.detection import private_text as ocr


def _fixture(path):
    """Entirely fictitious captions, moving ID badge and one-frame contact card."""
    # Read the user's existing Windows font. No font installation or font copies.
    font = (Path(os.environ["WINDIR"])/"Fonts"/"msyh.ttc").as_posix().replace(":", r"\:")
    def line(s,x,y,size,cond,color="white"):
        return (f"drawtext=fontfile='{font}':text='{s}':x={x}:y={y}:fontsize={size}:"
                f"fontcolor={color}:enable='{cond}'")
    vf = [
        line("主持人 林小雨",340,462,42,"lt(n,30)"),
        "drawbox=x=170:y=130:w=620:h=250:color=white:t=fill:enable='between(n,30,59)'",
        line("姓名：林小雨","245+3*(n-30)",153,34,"between(n,30,59)","black"),
        line("工号：ST9036","245+3*(n-30)",232,34,"between(n,30,59)","black"),
        line("SAMPLE STAFF","245+3*(n-30)",311,34,"between(n,30,59)","black"),
        line("demo@example.invalid",220,220,44,"eq(n,63)"),
    ]
    args = [*engine._base(), "-loglevel","error","-f","lavfi","-i",
            "color=c=0x1e3650:size=960x540:rate=30:duration=3",
            "-vf", ",".join(vf),*engine._H264,"-crf","17",str(path)]
    subprocess.run(args, check=True, cwd=engine.ROOT, env=engine._child_env(),
                   creationflags=engine._FLAGS)
    return path


class TextLogic(unittest.TestCase):
    def test_case_spacing_and_aliases(self):
        terms = {"blocked":{"林小雨","staff003"},"":{"samplestaff"}}
        self.assertIn("blocked",ocr._match("主讲人：林 小 雨",terms))
        self.assertIn("blocked",ocr._match("STAFF-００３",terms))
        self.assertIn("",ocr._match("Sample Staff",terms))
        self.assertEqual({},ocr._match("普通标题",terms))
        self.assertEqual({},ocr._match("联系人 林",terms))

    def test_generic_privacy_labeled_or_patterned(self):
        for label, sample in (("手机","+86 138-0000-0000"),("身份证","99999919990801001X"),
                              ("邮箱","demo+abc @example.invalid"),("姓名","姓名：林小雨"),
                              ("工号","工号：ST9036"),("学号","学号：AB0046"),
                              ("证件","Staff ID: XX-009")):
            with self.subTest(sample=sample):
                self.assertIn(label,ocr._match(sample,{})[""])
        for text in ("138000000000","1999年8月","学号","0000123","工号：A","工号查询","name"):
            self.assertEqual({},ocr._match(text,{}))

    def test_ctc_duplicate_and_blank(self):
        alphabet = ["","林","雨"]
        array = np.eye(3)[[1,1,0,1,2,2,0]]
        self.assertEqual(("林林雨",1.),ocr._decode(array,alphabet))
        self.assertEqual(("",0.),ocr._decode(np.eye(3)[[0,0,0]],alphabet))
        with self.assertRaises(ValueError):
            ocr._decode(np.ones((3,4)),alphabet)
        with self.assertRaises(ValueError):
            ocr._decode(np.full((4,3),np.nan),alphabet)

    def test_two_boxes_can_contain_one_badge(self):
        parts = [("工号",.93,[.1,.1,.1,.07]),("ST9036",.91,[.22,.1,.11,.07])]
        found = list(ocr._hits(parts,{}))
        self.assertEqual(len(found),1)
        self.assertIn("工号",found[0][1])
        self.assertAlmostEqual(found[0][3][2],.23)
        parts[1][2][:2] = [.1,.2]
        self.assertEqual(len(list(ocr._hits(parts,{}))),1)
        parts[1][2][:2] = [.4,.8]
        self.assertFalse(list(ocr._hits(parts,{})))

    def test_moving_text_separate_copies_and_episode(self):
        report = ocr._Report({"b":["Test"]},6,30)
        def word(x,score=.90):
            return ("TEST",score,[x,.8,.14,.09])
        report.add(0,[word(0),word(.75)])
        report.add(6,[word(.04,.98),word(.77)])
        report.add(12,[])
        report.add(18,[word(.08)])
        report.add(24,[])
        report.add(30,[])
        report.add(36,[word(.12)])
        items = report.finish()
        self.assertEqual(len(items),3)
        self.assertEqual(items[0]["box"][0],0)
        self.assertGreaterEqual(items[0]["box"][2],.25)
        self.assertAlmostEqual(items[0]["at"],6.5/30,places=5)
        self.assertEqual(items[0]["end"],.8)
        self.assertEqual(items[1]["end"],.4)
        self.assertGreater(items[2]["start"],items[0]["end"])

    def test_person_and_global_keywords(self):
        r = ocr._Report({"p1":["SAMPLE"],"p2":["林小雨"],"":["demo","***"]},6,30)
        box = [.2,.25,.12,.04]
        r.add(0,[("SAMPLE 林小雨",.77,box),("demo",.8,box),("OTHER",.9,box)])
        events = r.finish()
        self.assertEqual([e["pid"] for e in events],["p1","p2",""])
        self.assertFalse(events[0]["reliable"])
        self.assertTrue(events[-1]["reliable"])
        self.assertNotIn("林小雨",str(events))

    def test_sample_first_last_and_transient(self):
        frames = np.zeros((17,216,384,3),np.uint8)
        cv2.putText(frames[3],"DEMO",(45,95),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
        class Capture:
            stream = iter(frames)
            def read(self):
                frame = next(self.stream,None)
                return frame is not None, frame
        self.assertEqual([i for i,_ in ocr._samples(Capture(),6)],[0,3,6,12,16])

    def test_nonlocal_file_is_rejected(self):
        with self.assertRaises(ValueError):
            ocr.scan(engine.ROOT.parent/"other.mp4",{},lambda *_:None)

    def test_model_hashes(self):
        for name in (ocr.DET,ocr.REC,ocr.DICT):
            self.assertTrue(ocr.verified(name))


class TextModel(unittest.TestCase):
    @unittest.skipUnless((Path(os.environ.get("WINDIR",""))/"Fonts"/"msyh.ttc").is_file(),
                         "This bilingual test needs Microsoft's installed YaHei font")
    def test_bilingual_mp4(self):
        engine.TEMP.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=engine.TEMP) as folder:
            path = _fixture(Path(folder)/"sample.mp4")
            updates = []
            result = ocr.scan(path,{"p1":["林小雨"],"":["SAMPLE STAFF"]},
                              lambda value,msg:updates.append(value))
            self.assertEqual(updates[-1],1.)
            self.assertEqual(updates,sorted(updates))
            self.assertFalse(result["warnings"])
            self.assertEqual(result["sample_fps"],5.)
            self.assertTrue(16<=result["checked"]<=31)
            for secret in ("林小雨","ST9036","SAMPLE","demo@"):
                self.assertNotIn(secret,str(result))
            events = result["events"]
            people = [e for e in events if e["pid"]=="p1"]
            self.assertTrue(any(e["at"]<1 and e["box"][1]>.75 for e in people))
            self.assertTrue(any(1<e["at"]<2 and e["box"][1]<.4 for e in people))
            self.assertTrue(any("工号" in e["reason"] for e in events))
            self.assertTrue(any("工程文字关键词" in e["reason"] for e in events))
            self.assertTrue(any("邮箱" in e["reason"] and abs(e["at"]-63.5/30)<.001 for e in events))
            for event in events:
                self.assertTrue(0<=event["start"]<=event["at"]<event["end"]<=3.)
                x,y,w,h = event["box"]
                self.assertTrue(0<=x<x+w<=1.00001 and 0<=y<y+h<=1.00001)


if __name__=="__main__":
    unittest.main()
