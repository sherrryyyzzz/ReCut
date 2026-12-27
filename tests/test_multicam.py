from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2

from algorithms.optimization.multicam import combine,find_windows,_resolve_overlaps
from backend import projects
from configs.local import ROOT,SAMPLES


class CameraTests(unittest.TestCase):
    def test_agreement_uses_audio_clock_conflict_fails_closed(self):
        audio=dict(offset=-1.21, reliable=True, score=80, evidence=5, overlap=12)
        video=dict(offset=-1.25, reliable=True, score=87, overlap=12)
        timing,_=combine(audio,video)
        self.assertEqual(timing["method"],"both")
        self.assertEqual(timing["offset"],-1.21)
        self.assertIsNone(combine(audio,dict(video,offset=.2))[0])
        self.assertEqual(combine(None,video)[0]["method"],"visual")
        self.assertEqual(combine(audio,None)[0]["method"],"audio")
        self.assertIsNone(combine(None,dict(video,reliable=False))[0])

    def test_no_partial_or_duplicate_intervals(self):
        main=[dict(id=f"m{i}",start=i*3,end=i*3+3,role="main",video="a") for i in range(5)]
        timing=dict(offset=-1,score=88,reliable=True,overlap=10)
        with patch("algorithms.optimization.multicam.align_visual",return_value=timing):
            windows,report=find_windows(main,{"a":{}},{},10,"b")
        self.assertEqual([(s["start"],s["end"]) for s in windows],[(2.,5.),(5.,8.)])
        self.assertEqual(report[0]["matched"],2)
        extra=[dict(start=4,end=4.5)]
        self.assertEqual(_resolve_overlaps(windows+extra),windows[1:])

    def test_mixed_angle_import_and_restrictions(self):
        cv2.setNumThreads(2)
        with tempfile.TemporaryDirectory(dir=ROOT/"cache/temp") as d:
            doc=projects.make("sync","test")
            sources=[("v1","A","main",str(SAMPLES/"main.mp4")),
                     ("v2","B","alt",str(SAMPLES/"multicam.mp4"))]
            projects.ingest(doc,sources,Path(d),None,lambda *x:None)
            shots=doc["shots"]
            main=[s for s in shots if s["role"]=="main"]
            self.assertEqual(len(main),6)
            self.assertEqual(main[0]["event"],"")
            paired=[s for s in shots if s.get("paired")]
            self.assertEqual(len(paired),5)
            for s in paired:
                parent=next(m for m in main if m["id"]==s["paired"])
                self.assertAlmostEqual(s["start"]-parent["start"],1.25,delta=.05)
                self.assertEqual(s["event"],parent["event"])
            b=next(s for s in paired if s["paired"]==main[3]["id"])
            doc["settings"]["edits"][main[3]["id"]]={"exclude":True}
            self.assertEqual(projects.decisions(doc)[1][3]["use"],b["id"])
            for change in ({"exclude":True},{"event":""},{"event":"另一场活动"}):
                doc["settings"]["edits"][b["id"]]=change
                self.assertEqual(projects.decisions(doc)[1][3]["action"],"skip")
            doc["people"]=[dict(id="p1",name="p1")]
            doc["settings"]["blocked"]=["p1"]
            doc["settings"]["edits"][b["id"]]={"people":["p1"]}
            self.assertEqual(projects.decisions(doc)[1][3]["action"],"skip")
            self.assertNotIn("signals",projects.public(doc))

    def test_conflicting_pair_does_not_use_local_fallback(self):
        with patch("algorithms.optimization.multicam.align_audio", return_value=dict(
                offset=1., score=90,reliable=True)), patch(
                "algorithms.optimization.multicam.align_visual",return_value=dict(
                offset=-1.,score=92,reliable=True)), patch(
                "algorithms.optimization.multicam.match_window") as local:
            result,reports=find_windows([dict(video="m",id="a",role="main",start=0,end=3)],
                                        {"m":{}},{},8,"alt")
        self.assertEqual(result,[])
        self.assertIn("偏移差",reports[0]["reason"])
        local.assert_not_called()
