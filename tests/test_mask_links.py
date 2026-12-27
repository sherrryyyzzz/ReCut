"""Cross-camera link decisions with actual MP4 seeking and a tiny stand-in encoder."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from algorithms.detection import mask_links as links


RED = (0,0,230)
BLUE = (230,0,0)
GREEN = (0,230,0)


class _Colors:
    """One vector per colored rectangle. Only YuNet/SFace are substituted."""
    def detect(self, frame):
        foreground = np.uint8(frame.max(2)>90)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground)
        h,w = frame.shape[:2]
        faces = []
        for i in range(1,count):
            x,y,a,b,pixels = stats[i]
            if pixels<400:
                continue
            color = frame[labels==i].mean(0)
            faces.append(([x/w,y/h,a/w,b/h],color/np.linalg.norm(color)))
        return faces


def _box(x):
    return [x/320,60/180,48/320,60/180]


class MaskLinks(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]/"cache"/"temp"
        root.mkdir(parents=True,exist_ok=True)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory(dir=root)))
        (self.folder/"proxy").mkdir()
        self.doc = dict(videos=[], shots=[], settings={"overrides":{}})
        self.enterContext(patch.object(links,"_model",return_value=_Colors()))

    def video(self, name, faces):
        writer = cv2.VideoWriter(str(self.folder/"proxy"/f"{name}.mp4"),
                                 cv2.VideoWriter_fourcc(*"mp4v"),25.,(320,180))
        self.assertTrue(writer.isOpened())
        try:
            for i in range(20):
                frame = np.zeros((180,320,3),np.uint8)
                for _,x,color in faces:
                    frame[60:120,x:x+48] = color(i) if callable(color) else color
                writer.write(frame)
        finally:
            writer.release()

    def shot(self,name,*faces,role="main",**extra):
        self.video(name,faces)
        self.doc["videos"].append(dict(id=name,role=role,proxy=f"proxy/{name}.mp4"))
        times = [.0,.16,.32,.48,.64]
        shot = dict(id=name,role=role,video=name,start=0.,end=.8,people=[p for p,_,_ in faces],
                    observed={p:times[:] for p,_,_ in faces},
                    tracks={p:[[t,*_box(x)] for t in times] for p,x,_ in faces}, **extra)
        self.doc["shots"].append(shot)
        return shot

    def match(self,owners=("p1",),seed=None):
        return links.match(self.doc,self.folder,list(owners),seed=seed)

    def test_other_camera_new_id_follows_appearance_and_is_read_only(self):
        self.shot("a",("p1",32,RED))
        self.shot("b",("p2",222,RED),("p3",32,BLUE),role="alt")
        self.shot("c",("p1",32,RED),("p4",222,RED))
        before = copy.deepcopy(self.doc)
        result = self.match()
        self.assertEqual(set(result),{"b"})
        self.assertEqual(result["b"]["p1"]["source"],"a")
        self.assertEqual(result["b"]["p1"]["target"],"p2")
        self.assertGreater(result["b"]["p1"]["score"],.98)
        self.assertEqual(before,self.doc)

    def test_no_chain_through_a_candidate_or_a_flow_only_track(self):
        self.shot("a",("p1",32,RED))
        self.shot("b",("p2",32,(0,170,170)))
        self.shot("c",("p3",32,GREEN))
        weak = self.shot("d",("p4",32,RED))
        weak["observed"]["p4"] = [0.]
        self.assertEqual(set(self.match()),{"b"})

    def test_two_similar_people_or_competing_owners_abstain(self):
        self.shot("a",("p1",32,RED))
        self.shot("b",("p2",32,RED),("p3",222,RED))
        self.assertEqual(self.match(),{})
        self.shot("c",("p5",32,RED))
        self.assertEqual(self.match(("p1","p5")),{})

    def test_known_cooccurrence_vetoes_otherwise_strong_match(self):
        self.shot("a",("p1",32,RED))
        self.shot("b",("p2",222,RED))
        extra = self.shot("c",("p1",32,RED),("p2",222,BLUE))
        self.assertEqual(self.match(),{})
        extra["observed"]["p2"] = [.04,.24]
        extra["support"] = {"p1":[[.0,None]],"p2":[[.04,.32]]}
        self.assertEqual(self.match(),{})

    def test_selected_face_wins_and_invalid_seed_does_not_fall_back(self):
        self.shot("a",("p1",32,RED),("p9",222,BLUE))
        self.shot("b",("p2",222,RED),("p3",32,BLUE))
        self.shot("c",("p1",222,RED),("p3",32,BLUE))
        seed = dict(id="a",at=.211,box=_box(222))
        result = self.match(seed=seed)
        self.assertEqual(set(result),{"b"})
        self.assertEqual(result["b"]["p1"]["target"],"p3")
        for bad in (dict(id="missing"),dict(at=.8),dict(at=-1.),dict(box=[0,0,1,1]),
                    dict(box=_box(112)),dict(box=[0.,0.,0.,.5])):
            with self.subTest(bad=bad):
                self.assertEqual(self.match(seed={**seed,**bad}),{})
        self.assertEqual(self.match(("p1","p2"),seed=seed),{})

    def test_earlier_alt_seed_obeys_manual_slot_before_auto_pair(self):
        for name in ["first","second","third"]:
            self.shot(name,("p2",222,RED))
        self.shot("alt",("p1",32,RED),role="alt",paired="first")
        seed = dict(id="alt",at=.2,box=_box(32))
        self.assertEqual(set(self.match(seed=seed)),{"second","third"})
        self.doc["settings"]["overrides"] = {"second":"alt"}
        result = self.match(seed=seed)
        self.assertEqual(set(result),{"third"})
        self.assertEqual(result["third"]["p1"]["source"],"alt")

    def test_single_good_frame_does_not_establish_identity(self):
        self.shot("a",("p1",32,RED))
        self.shot("b",("p2",222,lambda i: RED if i==4 else BLUE))
        self.assertEqual(self.match(),{})

    def test_cache_includes_failures_and_invalidates_changed_proxy(self):
        self.shot("a",("p1",32,RED))
        self.shot("b",("p2",222,RED))
        self.shot("c",("p3",32,(0,0,0)))
        first = self.match()
        self.assertEqual(set(first),{"b"})
        with patch.object(links,"_frame",side_effect=AssertionError("decoded again")):
            self.assertEqual(self.match(),first)
        self.video("b",[("p2",222,BLUE)])
        self.assertEqual(self.match(),{})

    def test_rejects_nonlocal_or_hardlinked_proxy(self):
        self.shot("a",("p1",32,RED))
        self.shot("b",("p2",222,RED))
        for value in ("proxy/../proxy/b.mp4",str(self.folder/"proxy"/"b.mp4"),"https://local/b.mp4"):
            self.doc["videos"][1]["proxy"] = value
            self.assertEqual(self.match(),{})
        self.doc["videos"][1]["proxy"] = "proxy/b.mp4"
        (self.folder/"alias.mp4").hardlink_to(self.folder/"proxy"/"b.mp4")
        self.assertEqual(self.match(),{})
