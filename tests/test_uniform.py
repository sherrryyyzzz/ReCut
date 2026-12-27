"""Synthetic colour patches and local event metadata. No external photos required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np

from algorithms.detection import uniform
from algorithms.detection.body_tracking import BodyTracker
from algorithms.detection.reid import BodyIndex, link_tracks
from backend import projects
from configs.local import ROOT
from tests.test_reid import shot, track


BLUE = (220, 70, 10)
GREEN = (0, 170, 20)
RED = (20, 20, 230)
WHITE = (235, 235, 235)
BLACK = (24, 24, 24)


def patch(top=BLUE, lower=BLACK, shoes=WHITE):
    result = np.zeros((160, 52, 3), np.uint8)
    result[0:24] = 105
    result[24:84] = top
    result[84:136] = lower
    result[136:] = shoes
    return result


def outfit(top=BLUE, lower=BLACK, shoes=WHITE):
    frame = np.full((200,100,3), 42, np.uint8)
    frame[20:180,24:76] = patch(top, lower, shoes)
    return uniform.sample(frame,[.24,.1,.52,.8])


def dress(tr, *args, **kw):
    tr.outfits=[outfit(*args, **kw)]*3
    return tr


def team():
    near=shot("near")
    first=dress(track("a",near),lower=BLACK)
    other=dress(track("b",near,vec=(.6,.8)),lower=GREEN)
    back=dress(track("c",shot("far","alt"),vec=(.99,.01)),lower=BLACK)
    return first,other,back


class UniformTests(unittest.TestCase):
    def test_stable_parts_only(self):
        a=outfit()
        self.assertIsNone(uniform.aggregate([a]))
        self.assertTrue(uniform.compare(a,outfit(lower=GREEN)).conflict)
        self.assertTrue(uniform.compare(a,outfit(shoes=BLACK)).conflict)
        self.assertFalse(uniform.compare(a,outfit(top=RED)).similar_top)
        self.assertFalse(uniform.compare(a,outfit(top=(217,74,12))).conflict)
        inconsistent=uniform.aggregate([a,outfit(lower=GREEN)])
        self.assertFalse(inconsistent.valid[1])
        self.assertFalse(uniform.compare(inconsistent, outfit(lower=RED)).conflict)
        clipped=uniform.sample(np.full((100,40,3), 90, np.uint8), [.1,.05,.8,.95])
        self.assertEqual(list(clipped.valid),[True,False,False])
        self.assertIsNone(uniform.sample(np.zeros((50,40,3), np.uint8),[0,0,1,.8]))

    def test_rivals_available_before_merge_even_when_candidate_imported_first(self):
        for order in ([0,1,2],[2,1,0],[2,0,1]):
            a,b,c=team()
            link_tracks([[a,b,c][i] for i in order])
            self.assertEqual(len({a.person,b.person,c.person}),3)
            self.assertEqual(c.link["method"],"review")
            self.assertTrue(c.link["uniform"])
            self.assertEqual(c.link["possible"],[a.person,b.person])
            self.assertEqual([ch["reference"] for ch in c.link["choices"]],["a","b"])
            self.assertIn("下装",c.link["choices"][1]["detail"])
            self.assertEqual(c.link["choices"][0]["reference"],c.link["reference"])

    def test_distinctive_lower_and_shoe_colour_veto_high_reid_cosine(self):
        for changes in (dict(shoes=BLACK),dict(lower=WHITE)):
            a=dress(track("a",shot("a")))
            b=dress(track("b",shot("b")),**changes)
            link_tracks([a,b])
            self.assertNotEqual(a.person,b.person)
            self.assertTrue(b.link["uniform"])
            self.assertEqual(b.link["method"],"review")
            self.assertIn("差异",b.link["choices"][0]["detail"])

    def test_local_conflict_demotes_high_cosine_but_keeps_both_choices(self):
        same=shot("team")
        a=dress(track("a",same),lower=GREEN)
        b=dress(track("b",same,vec=(.95,.31)))
        c=dress(track("c",shot("another")))
        link_tracks([a,b,c])
        self.assertEqual(c.link["method"],"review")
        self.assertEqual(c.link["reference"],b.key)
        self.assertEqual(c.link["possible"],[b.person,a.person])
        first,second=c.link["choices"]
        self.assertLess(first["similarity"],second["similarity"])
        self.assertIn("差异",second["detail"])

    def test_clear_shirt_without_conflicting_evidence_can_link(self):
        a=dress(track("a",shot("a")))
        b=dress(track("b",shot("b")))
        link_tracks([a,b])
        self.assertEqual(a.person,b.person)
        self.assertEqual(b.link["method"],"body")

    def test_clipped_legs_cannot_supply_confirmatory_evidence(self):
        a,b = (dress(track(k,shot(k))) for k in ("a","b"))
        for observed in b.outfits:
            observed.valid[1:] = False
        link_tracks([a,b])
        self.assertNotEqual(a.person,b.person)
        self.assertIn("只能比对上衣",b.link["reason"])

    def test_other_face_ids_in_different_cameras_stay_separate(self):
        a=dress(track("a",shot("a",faces=["p1"]),faces={"p1":4}))
        b=dress(track("b",shot("b",faces=["p2"]),vec=(.6,.8),faces={"p2":4}))
        link_tracks([a,b])
        self.assertEqual((a.person,b.person),("p1","p2"))
        self.assertEqual(b.link["method"],"review")
        self.assertIn("人脸",b.link["reason"])

    def test_repeated_face_support_and_body_confirmation_can_resolve_teammates(self):
        a,b,c=team()
        a.faces.update({"p1":4})
        b.faces.update({"p2":4})
        c.faces.update({"p1":3})
        link_tracks([a,b,c])
        self.assertEqual(c.person,"p1")
        self.assertEqual(c.link["method"],"joint")
        self.assertTrue(c.link["uniform"])

    def test_a_single_face_vote_must_not_settle_uniform_collision(self):
        a,b,c=team()
        a.faces.update({"p1":4})
        b.faces.update({"p2":4})
        c.faces.update({"p1":1})
        link_tracks([a,b,c])
        self.assertNotEqual(c.person,"p1")
        self.assertEqual(c.link["method"],"review")
        self.assertEqual(set(c.link["possible"]),{"p1","p2"})

    def test_blocking_second_uniform_candidate_holds_other_view(self):
        a,b,c=team()
        doc=projects.make("test","team")
        doc["shots"]=[a.shot,c.shot]
        with TemporaryDirectory(dir=ROOT/"cache/temp") as d:
            index=BodyIndex(Path(d),None)
            index.tracks=[a,b,c]
            index.finish(doc)
        self.assertNotIn("outfit",json.dumps(doc))
        self.assertNotIn("colours",json.dumps(doc))
        doc["settings"]["blocked"]=[b.person]
        public=projects.public(doc)
        self.assertEqual(public["shots"][1]["hold"],[c.key])
        self.assertEqual(public["plan"][0]["action"],"skip")
        doc["settings"]["bindings"]={c.key:a.person}
        self.assertEqual(projects.public(doc)["plan"][0]["action"],"replace")

    def test_similar_shirts_cannot_restore_last_seen_id_after_full_occlusion(self):
        class Models:
            def detect(self, frame):
                return [([x/240,.1,52/240,.8], .92) for x in (30,130) if frame[60,x,0]]
            def embed(self, frame, box):
                return np.array([1.,0.])
        frame=np.zeros((200,240,3),np.uint8)
        frame[20:180,30:82] = patch()
        frame[20:180,130:182] = patch()
        tr=BodyTracker(Models())
        self.assertEqual(set(tr.step(frame,0)),{"b1","b2"})
        self.assertFalse(tr.step(np.zeros_like(frame),.25))
        frame[:,130:]=0
        # The remaining player reappears where the first had been. Distance
        # alone cannot establish that the returning player is that same one.
        self.assertEqual(set(tr.step(frame,.50)),{"b3"})

    def test_unresolved_uniform_candidate_is_not_a_new_reference(self):
        a,b,c=team()
        d=track("d",shot("extra"),vec=(.995,.004))
        link_tracks([a,b,c,d])
        self.assertNotEqual(d.person,c.person)
        self.assertEqual(d.link["method"],"review")
