"""Only an evidenced trip off screen may remove a person's mask."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from algorithms.optimization import mosaic
from backend import projects


class TestMaskPresence(unittest.TestCase):
    def setUp(self):
        d = self.doc = projects.make("fixture", "离场后回来")
        d["people"] = [dict(id=who,name=who) for who in ("a","b")]
        d["videos"] = [dict(id="v1",source="raw/test.mp4",role="main")]
        depart = [[i/10,round(.24-i*.04,6),.2,.08,.13] for i in range(7)]
        arrive = [[round(2.4+i/10,6),round(.92-i*.04,6),.24,.08,.13] for i in range(7)]
        a = depart+arrive
        b = [[i/10,.5,.3,.08,.13] for i in range(32)]
        self.shot = dict(id="s",video="v1",role="main",start=7.,end=10.2,people=["a","b"],
                         tracks={"a":a,"b":b},observed={"a":[r[0] for r in a]},
                         support={"a":[[0.,.64],[2.4,None]]},event="",tracking={"frames":80},
                         incomplete={"a":True},exclude=False)
        self.style = {}
        d["shots"] = [self.shot]
        d["settings"].update(blocked=["a","b"],mosaic=["a","b"],mosaic_styles={"a":self.style})
        self.original = mosaic._follow(a,[],3.2,allow_partial=True)[0]
        self.key = mosaic.path_key(self.original)

    def plan(self):
        return projects.decisions(self.doc)[1][0]

    def select(self,*segments):
        self.style["retracks"] = {"s":{self.key:list(segments)}}

    def test_preserve_raw_key_and_other_actor(self):
        before = deepcopy(self.doc)
        c = self.plan()
        self.assertEqual(c["mosaic_keys"][0],self.key)
        self.assertEqual(c["mosaic_absent"],[[[.8,2.2]],[]])
        self.assertEqual(c["mosaic_resumed"],[[2.2],[]])
        self.assertTrue(c["mosaic_review"])
        self.assertFalse(c["mosaic_full"] or c["mosaic_partial"])
        self.assertFalse(any(r[3:]==[1.,1.] for r in c["mosaic"][0]))
        self.assertEqual(c["mosaic"][1],mosaic._follow(self.shot["tracks"]["b"],[],3.2)[0])
        path = c["mosaic"][0]
        self.assertEqual(mosaic._interpolate(.76,*mosaic._bracket(path,.76))[0],0)
        self.assertGreater(mosaic._interpolate(2.2,*mosaic._bracket(path,2.2))[0],.6)
        self.assertTrue(all(p[0]<q[0] for p,q in zip(path,path[1:])))
        self.assertEqual(c["mosaic_absent"],projects.clips_for(self.doc)[0]["mosaic_absent"])
        self.assertEqual(c["mosaic_absent"],projects.mask_samples(self.doc,"a")[0]["mosaic_absent"])
        self.assertEqual(before,self.doc)

    def test_do_not_use_missing_observations_or_ambiguous_ids(self):
        original = deepcopy(self.shot)
        for changes in (dict(observed={}),dict(view={"cuts":1}),
                        dict(support={"a":[[0,None]]}),
                        dict(observed={"a":[.4,.6,2.4]})):
            self.shot.update(changes)
            self.assertNotIn("mosaic_absent",self.plan())
            self.assertEqual(self.plan()["mosaic"][0],self.original)
            self.shot.update(deepcopy(original))
        self.shot["tracks"]["c"] = [[.88,.01,.2,.05,.08]]
        self.assertNotIn("mosaic_absent",self.plan())

    def test_stationary_at_border_and_center_occlusion_stay_protected(self):
        for x in (0.,.35):
            for r in self.shot["tracks"]["a"]:
                r[1] = x
            self.assertTrue(self.plan()["mosaic_partial"])
            self.assertNotIn("mosaic_absent",self.plan())
            self.assertNotIn("mosaic_resumed",self.plan())

    def test_body_still_present_vetoes_exit(self):
        self.shot.update(face_people=["a","b"],bodies=[
            dict(id="body",method="face",person="a",
                 path=dict(points=[[0.,.1,.1,.25,.8]],support=[[0.,3.2]]))])
        self.assertNotIn("mosaic_absent",self.plan())

    def test_media_evidence_required_when_available(self):
        self.doc["videos"][0]["proxy"] = "proxy/v1.mp4"
        with patch("algorithms.optimization.mask_presence._proxy_interval",return_value=None):
            self.assertNotIn("mosaic_absent",self.plan())
        with patch("algorithms.optimization.mask_presence._proxy_interval",return_value=[.66,2.36]):
            self.assertNotIn("mosaic_absent",self.plan())
        with patch("algorithms.optimization.mask_presence._proxy_interval",return_value=[.92,2.04]):
            self.assertEqual(self.plan()["mosaic_absent"],[[[.92,2.04]],[]])

    def test_reselect_inside_gap_and_undo(self):
        self.style["offsets"] = {"s":{self.key:[[.2,.02,0.]]}}
        original = self.plan()
        seed = dict(start=1.1,path=[[1.1,.35,.2,.14,.25]])
        self.select(seed)
        plan = self.plan()
        self.assertEqual(plan["mosaic_absent"],[[[.8,1.1]],[]])
        self.assertNotIn("mosaic_resumed",plan)
        self.assertEqual(plan["mosaic"][0][-1],seed["path"][0])
        self.assertEqual(plan["mosaic"][0][:5],original["mosaic"][0][:5])
        self.style.pop("retracks")
        self.assertEqual(self.plan(),original)

    def test_manual_absences_return_and_later_loss_keep_separate_widths(self):
        first = dict(start=.12,path=[[.12,.1,.1,.1,.2],[1.,.8,.1,.1,.2],
                                     [1.999999,.7,.2,.1,.2],[2.,0.,0.,1.,1.],
                                     [2.299999,0.,0.,1.,1.],[2.3,.6,.2,.1,.2]],
                     absent=[[.5,1.]],resumed=[1.,2.3])
        self.select(first)
        plan = self.plan()
        self.assertEqual(plan["mosaic_absent"],[[[.5,1.]],[]])
        self.assertEqual(plan["mosaic_resumed"],[[1.,2.3],[]])
        self.assertTrue(plan["mosaic_partial"])
        self.assertEqual(plan["mosaic_widths"][0][1:],[[.12,.1],[2.,1.],[2.3,.1]])
        self.select(first,dict(start=1.6,path=[[1.6,.4,.3,.1,.3]],absent=[[1.9,2.5]],resumed=[2.5]))
        replaced = self.plan()
        self.assertEqual(replaced["mosaic_absent"],[[[.5,1.],[1.9,2.5]],[]])
        self.assertEqual(replaced["mosaic_resumed"],[[1.,2.5],[]])
        self.assertFalse(replaced["mosaic_partial"])

    def test_invalid_manual_ranges(self):
        for key,values in (("absent",[None, [None], [[.2,.5]], [[.5,.4]], [[.4,3.3]], [[.4,.5],[.49,.6]],
                                      [[.3,.4,.5]], [[.4,float("nan")]], [[True,2.]], [[.4,.40000001]]]),
                           ("resumed",[[.2],[.3,.3],[.4,.3],[3.2],[False],[float("nan")]])):
            for value in values:
                self.select({"start":.2,"path":[[.2,.3,.4,.2,.1]],key:value})
                with self.subTest(key=key,value=value),self.assertRaises(ValueError):
                    self.plan()
        self.select(dict(start=.2,path=[[.2,.3,.4,.2,.1],[.8,0.,0.,1.,1.]],lost=.8,absent=[[.6,1.]]))
        with self.assertRaises(ValueError):
            self.plan()
