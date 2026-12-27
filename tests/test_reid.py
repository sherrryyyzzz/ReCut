"""Identity tracking, re-identification and privacy decisions, no external media."""
import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from configs.local import ROOT
from algorithms.detection.reid import BodyIndex, Tracklet, link_tracks, _associate
from backend import projects, identities
import numpy as np


def shot(vid, role="main", faces=()):
    return dict(id=vid+"_s1", video=vid, role=role, start=0, end=2., exclude=False,
                face_people=list(faces), people=list(faces), tracks={}, observed={}, support={},
                incomplete={}, event="same", tracking={"frames":50})


def track(name, s, vec=(1.,0.), n=3, faces=None):
    vector=np.asarray(vec,dtype=np.float32)
    vector /= np.linalg.norm(vector)
    return Tracklet(name,s,faces=Counter(faces or {}),samples=[vector]*n,spans=[[0.,2.]],
                    rows=[[i/10,.05,.08,.15,.8] for i in range(20)],observed=[0.,1.])


class TestReid(unittest.TestCase):
    def test_face_inside_one_head_only(self):
        boxes={"a":[.1,.1,.3,.8]}
        face={"p1":[.17,.13,.08,.12]}
        self.assertEqual(_associate(face,boxes),{"a":"p1"})
        self.assertEqual(_associate(face,dict(boxes,b=boxes["a"])),{})
        self.assertEqual(_associate(dict(face,p2=face["p1"]),boxes),{})
        self.assertEqual(_associate({"p1":[.17,.6,.08,.12]},boxes),{})

    def test_face_in_later_camera_can_anchor_back_view(self):
        a=track("t1",shot("front"))
        b=track("t2",shot("back",faces=["p5"]),(.94,.3),faces={"p5":4})
        link_tracks([a,b])
        self.assertEqual((a.person,b.person),("p5","p5"))
        self.assertTrue(a.link["cross"])
        self.assertEqual(a.link["method"],"body")

    def test_simultaneous_people_and_ambiguous_clothing_stay_separate(self):
        cam=shot("a")
        a,b=track("t1",cam),track("t2",cam,(.99,.03))
        c=track("t3",shot("b","alt"))
        link_tracks([a,b,c])
        self.assertEqual(len({a.person,b.person,c.person}),3)
        self.assertEqual(c.link["method"],"review")
        self.assertEqual(set(c.link["possible"]),{a.person,b.person})

    def test_weak_and_single_observations_cannot_auto_merge(self):
        a=track("t1",shot("a"))
        b=track("t2",shot("b"),n=1)
        c=track("t3",shot("c"),vec=(0,1))
        link_tracks([a,b,c])
        self.assertEqual(b.link["method"],"review")
        self.assertEqual(c.link["method"],"new")
        self.assertEqual(len({a.person,b.person,c.person}),3)

    def test_conflicting_face_ids_require_review(self):
        a=track("t1",shot("a",faces=["p1"]),faces={"p1":4})
        b=track("t2",shot("b",faces=["p2"]),faces={"p2":5})
        link_tracks([a,b])
        self.assertEqual((a.person,b.person),("p1","p2"))
        self.assertEqual(b.link["method"],"review")

    def test_repeated_face_and_body_votes_disambiguate_fragments(self):
        a=track("t1",shot("a",faces=["p1"]),faces={"p1":4})
        b=track("t2",shot("b",faces=["p2","p1"]),faces={"p1":5,"p2":6})
        link_tracks([a,b])
        self.assertEqual(b.person,"p1")
        self.assertEqual(b.link["method"],"joint")

    def test_unstable_track_cannot_bridge_two_identities(self):
        a=track("1",shot("a"))
        b=track("2",shot("b"),vec=(.8,.6))
        c=track("3",shot("c"),vec=(.28,.96))
        link_tracks([a,b,c])
        self.assertEqual(a.person,b.person)
        self.assertNotEqual(b.person,c.person)

    def make_doc(self, vec=(.6,.8)):
        doc=projects.make("test","test")
        doc["shots"]=[shot("a"),shot("b","alt")]
        doc["videos"]=[dict(id=k,source=k+".mp4") for k in ("a","b")]
        with TemporaryDirectory(dir=ROOT/"cache/temp") as tmp:
            index=BodyIndex(Path(tmp),None)
            index.tracks=[track("t1",doc["shots"][0]),track("t2",doc["shots"][1],vec)]
            index.finish(doc)
        return json.loads(json.dumps(doc))

    def test_no_descriptors_or_raw_paths_in_public_result(self):
        doc=self.make_doc()
        public=projects.public(doc)
        self.assertTrue(public["shots"][0]["has_positions"])
        self.assertNotIn("path",public["shots"][0]["bodies"][0])
        self.assertIn("points",identities.positions(doc["shots"][0])["bodies"]["t1"])
        self.assertNotIn("prototype",json.dumps(doc))
        self.assertNotIn("embedding",json.dumps(doc))

    def test_matched_body_blocked_in_both_cameras(self):
        doc=self.make_doc((.99,.12))
        doc["settings"]["blocked"]=["b1"]
        self.assertEqual(projects.public(doc)["plan"][0]["action"],"skip")
        with self.assertRaises(ValueError):
            projects.clips_for(doc)
        doc["settings"]["overrides"]={"a_s1":"b_s1"}
        with self.assertRaises(ValueError):
            projects.decisions(doc)

    def test_uncertain_appearance_holds_either_direction_until_review(self):
        doc=self.make_doc()
        st=doc["settings"]
        for denied in ("b1","b2"):
            st["blocked"]=[denied]
            self.assertEqual(projects.public(doc)["plan"][0]["action"],"skip")
            with self.assertRaises(ValueError):projects.clips_for(doc)
        st["blocked"]=["b1"]
        st["bindings"]={"t2":"b2"}
        self.assertEqual(projects.public(doc)["plan"][0]["action"],"replace")
        st["bindings"]={"t2":"b1"}
        self.assertEqual(projects.public(doc)["plan"][0]["action"],"skip")
        self.assertEqual(doc["shots"][1]["people"],["b2"])

    def test_manual_split_and_invalid_overlap(self):
        doc=self.make_doc((1,0))
        st=doc["settings"]
        st["labels"]={"m1":"分开"}
        st["bindings"]={"t2":"m1"}
        self.assertEqual(projects.public(doc)["shots"][1]["people"],["m1"])
        st["bindings"]={"t2":"unknown"}
        with self.assertRaises(ValueError):projects.public(doc)
        st["bindings"]={"unknown":"b1"}
        with self.assertRaises(ValueError):projects.public(doc)
        st["bindings"]={"t2":"b1"}
        s=doc["shots"][1]
        s["bodies"].append(dict(s["bodies"][0],id="t3"))
        with self.assertRaises(ValueError):projects.public(doc)

    def test_gap_disables_dynamic_crop(self):
        doc=self.make_doc()
        doc["shots"][0]["bodies"][0]["path"]["support"]=[[0,.25],[.55,2]]
        doc["settings"]["blocked"]=["b1"]
        self.assertFalse(projects.public(doc)["plan"][0]["can_crop"])
