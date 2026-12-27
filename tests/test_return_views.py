from configs import local
from algorithms.detection.face_runs import collapse_fragments
from algorithms.detection.reid import Tracklet
from algorithms.detection.return_views import flag_return_views
from backend import projects
from collections import Counter
import tempfile
from pathlib import Path
import unittest
import cv2
import numpy as np


class LocalSwitches(unittest.TestCase):
    @staticmethod
    def observations():
        doc = projects.make("test","test")
        doc["people"] = [{"id":"p1"},{"id":"p2"}]
        a = [0,.2,.4,1.,1.2,1.4]
        b = [.6,.8]
        def path(t):
            return [t,.44,.23,.13,.20]
        s = dict(id="m",people=["p1","p2"],observed={"p1":a,"p2":b},
                 support={"p1":[[0,.6],[1,None]],"p2":[[.6,1.]]},incomplete={},
                 tracks={"p1":list(map(path,a)),"p2":list(map(path,b))})
        doc["shots"] = [s]
        t = Tracklet("t",s,faces=Counter(p1=6,p2=2),spans=[[0,None]],
                     rows=[[u,.32,.2,.37,.68] for u in sorted(a+b)],observed=sorted(a+b))
        return doc, t

    def test_supported_local_switch(self):
        doc,tr = self.observations()
        self.assertEqual(collapse_fragments(doc,[tr]),1)
        self.assertEqual(tr.faces,Counter(p1=8))
        self.assertEqual(len(doc["people"]),1)
        self.assertTrue(tr.shot["incomplete"]["p1"])

    def test_no_merge_at_crossing_cut_repeated_id_or_gap(self):
        for case in ("cut","reappears","overlap","movement","crossing","gap"):
            with self.subTest(case):
                doc,tr = self.observations()
                tracks = [tr]
                if case=="cut":tr.shot["view"]={"cuts":1}
                if case=="reappears":doc["shots"].append(dict(people=["p2"]))
                if case=="overlap":tr.shot["support"]["p1"][0][1]=.8
                if case=="movement":tr.shot["tracks"]["p2"][1][1]=.78
                if case=="crossing":tracks.append(Tracklet("n",tr.shot,rows=tr.rows[:2]))
                if case=="gap":tr.spans=[[0,.4],[.8,None]]
                self.assertEqual(collapse_fragments(doc,tracks),0)


class ReturnViews(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=local.CACHE/"temp")
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.doc = projects.make("test","test")
        self.doc["people"]=[dict(id=k) for k in ["p1","p2","p3"]]
        self.doc["videos"]=[dict(id="v")]
        self.doc["settings"]["blocked"]=["p1"]
        self.doc["shots"]=[]
        for i in range(3):
            pid="p2" if i==1 else "p1"
            rows = [[t,.44,.32,.15,.23] for t in [0,.2,.4,.6]]
            self.doc["shots"].append(dict(id=str(i),video="v",role="main",start=4*i,end=4*i+4,
                thumb="same.jpg",people=[pid],observed={pid:[r[0] for r in rows]},tracks={pid:rows}))
        for i,name in enumerate(("same","other")):
            image=np.random.default_rng(i).integers(0,255,(96,128,3),dtype=np.uint8)
            cv2.imencode(".jpg",image)[1].tofile(str(self.folder/(name+".jpg")))

    def test_guard_never_a_positive_match_and_can_be_reviewed(self):
        flag_return_views(self.doc,self.folder)
        shots,plan = projects.decisions(self.doc)
        self.assertEqual(shots[1]["people"],["p2"])
        self.assertEqual(shots[1]["guard_reason"],"return")
        self.assertEqual(plan[1]["action"],"skip")
        self.doc["settings"]["edits"]={"1":{"cleared":["p1"]}}
        self.assertEqual(projects.decisions(self.doc)[1][1]["action"],"keep")
        self.doc["settings"]["blocked"]=["p3"]
        self.assertEqual(projects.decisions(self.doc)[1][1]["action"],"keep")

    def test_no_inference_without_repeat_view_or_occupant(self):
        shots=self.doc["shots"]
        shots[2]["thumb"]="other.jpg"
        flag_return_views(self.doc,self.folder)
        self.assertNotIn("return_risks",shots[1])
        shots[2]["thumb"]="same.jpg"
        for r in shots[1]["tracks"]["p2"]:r[1]=.06
        flag_return_views(self.doc,self.folder)
        self.assertNotIn("return_risks",shots[1])
        shots[1]["tracks"]={}
        shots[1]["observed"]={}
        flag_return_views(self.doc,self.folder)
        self.assertNotIn("return_risks",shots[1])
