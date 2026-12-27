"""An automatic body suggestion can be disproved only for one local mask."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from algorithms.optimization import mask_conflict
from backend import identities


def _shot(sid, start, pid):
    times = [n/5 for n in range(10)]
    return dict(id=sid, start=start, end=start+2., role="main", video="cam",
                people=[pid], face_people=[pid], observed={pid:times},
                tracks={pid:[[t,.40,.36,.20,.31] for t in times]}, incomplete={},
                view=dict(cuts=0, simultaneous=1), bodies=[])


def _body(track, pid):
    times = [n/5 for n in range(10)]
    return dict(id=track, person=pid, anchor=pid, method="face",
                path=dict(support=[[0.,2.]], observed=times,
                          points=[[t,.30,.32,.40,.64] for t in times]))


class TestMaskConflict(TestCase):
    def setUp(self):
        self.state = dict(blocked=["owner"], mosaic=["owner"], edits={}, overrides={})
        shots = [_shot("source",0,"owner"), _shot("repeat",2,"owner"),
                 _shot("other",4,"guest"), _shot("held",6,"guest")]
        self.doc = dict(shots=shots, settings=self.state,
                        videos=[dict(id="cam",proxy="proxy/cam.mp4")])
        shots[0]["bodies"] = [_body("ref","owner")]
        self.held = shots[-1]
        self.proposal = _body("proposed","unknown")
        self.proposal.update(anchor="", method="review",
                             choices=[dict(candidate="owner",reference="ref")])
        self.held["bodies"] = [self.proposal]
        self.vectors = {s["start"]:np.tile([1.,0.] if i<2 else [0.,1.], (3,1))
                        for i,s in enumerate(shots)}
        self.enterContext(patch.object(mask_conflict.links,"_local",return_value=True))
        self.enterContext(patch.object(mask_conflict.links,"_evidence",
            side_effect=lambda file,start,*a,**kw: self.vectors[start]))

    def run_plan(self):
        before = deepcopy(self.doc)
        shots = deepcopy(self.doc["shots"])
        identities.resolve(shots,self.state,{"owner","guest","unknown","more"})
        original = deepcopy(shots)
        mask_conflict.resolve(self.doc,shots,Path("."))
        self.assertEqual(before,self.doc)
        self.assertEqual(shots[:-1],original[:-1])
        self.assertEqual(shots[-1]["bodies"],original[-1]["bodies"])
        return shots[-1]

    def assert_held(self):
        shot = self.run_plan()
        self.assertTrue(shot["hold"])
        self.assertIn("owner",shot["hold_ids"]["unknown"])
        self.assertNotIn("mask_conflict_review",shot)

    def test_positive_multiframe_references_for_both_people_are_required(self):
        shot = self.run_plan()
        self.assertFalse(shot["hold"])
        self.assertNotIn("hold_ids",shot)
        self.assertTrue(shot["mask_conflict_review"])
        for t in self.vectors:
            with self.subTest(start=t), patch.dict(self.vectors,{t:None}):
                self.assert_held()
            with self.subTest(start=t), patch.dict(self.vectors,{t:self.vectors[t][:2]}):
                self.assert_held()

    def test_match_uncertain_or_bad_witness_never_disproves_a_hold(self):
        for start, example in [(4,[1.,0.]), (2,[0.,1.]), (6,[.4,.9165])]:
            with self.subTest(start=start), patch.dict(self.vectors,{start:np.tile(example,(3,1))}):
                self.assert_held()
        self.vectors[6][0] = [.36,.933]
        self.assert_held()
        self.vectors[6][0] = [np.nan,np.nan]
        self.assert_held()

    def test_wrong_body_or_partial_track_is_not_cleared(self):
        path = self.proposal["path"]
        for override in (dict(support=[[0.,1.],[1.4,2.]]),
                         dict(observed=path["observed"][:5]),
                         dict(points=[[t,.05,.32,.40,.64] for t in path["observed"]])):
            with self.subTest(override=override), patch.dict(path,override):
                self.assert_held()
        self.doc["shots"][0]["bodies"][0]["anchor"] = ""
        self.assert_held()

    def test_no_exceptions_for_group_cuts_guard_links_or_another_camera(self):
        for override in (dict(role="alt"),dict(distant_group=True),dict(exclude=True),
                         dict(view=dict(simultaneous=2,cuts=0)),dict(view=dict(simultaneous=1,cuts=1)),
                         dict(mask_links={"owner":dict(target="guest")}),dict(guard=True),
                         dict(observed={"guest":[.2,.4,.6]}),
                         dict(bodies=[self.proposal,_body("another","more")])):
            with self.subTest(override=override), patch.dict(self.held,override):
                self.assert_held()

    def test_manual_settings_and_other_policies_are_preserved(self):
        for override in (dict(blocked=["owner","more"]),dict(mosaic=[]),
                         dict(blocked=["more","owner"],mosaic=["owner","more"]),
                         dict(edits={"held":{"people":["guest","unknown"]}}),
                         dict(overrides={"held":"skip"})):
            with self.subTest(override=override), patch.dict(self.state,override):
                self.assertTrue(self.run_plan()["hold"])
        for key in ("offsets","retracks","sizes"):
            style = {"owner":{key:{"held":{}}}}
            with self.subTest(key=key), patch.dict(self.state,mosaic_styles=style):
                self.assert_held()
            with self.subTest(seed=key), patch.dict(self.doc,_mask_seed_styles=style):
                self.assert_held()

    def test_other_risks_and_directly_selected_people_keep_protection(self):
        with patch.dict(self.proposal,uniform=True):
            self.assert_held()
        with patch.dict(self.doc["shots"][2],mask_links={"owner":dict(target="guest")}):
            self.assert_held()
        with patch.dict(self.proposal,anchor="owner"):
            self.assert_held()
        with patch.dict(self.state,bindings={"ref":"owner"}):
            self.assert_held()
        with patch.dict(self.held,face_people=["owner"]):
            self.assert_held()
