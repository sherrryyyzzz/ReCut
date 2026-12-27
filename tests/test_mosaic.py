"""Per-person policy, localization and safe fallbacks on project snapshots."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from backend import projects


def face(x):
    return [[i/10, x+i*.009, .26, .1, .16] for i in range(10)]


def body(pid, key="t"):
    rows = [[i/10,.05,.15,.44,.85] for i in range(10)]
    return dict(id=key,person=pid,method="face",path=dict(points=rows,support=[[0,1]]))


class TestMosaicPlan(unittest.TestCase):
    def setUp(self):
        self.doc = d = projects.make("fixture","讲话镜头")
        d["people"]=[dict(id=p,name=p) for p in ("a","b","c")]
        d["videos"]=[dict(id=v,source=v+".mp4") for v in ("primary","backup")]
        self.shot = dict(id="s",role="main",start=3,end=4,people=["a"],event="talk",
                         tracks={"a":face(.15)},video="primary",exclude=False,
                         incomplete={},tracking={"frames":30})
        self.alt = dict(id="t",role="alt",start=0,end=.8,people=[],event="talk",
                        video="backup",exclude=False)
        d["shots"]=[self.shot,self.alt]
        self.st=d["settings"]
        self.st.update(blocked=["a"],mosaic=["a"])

    def result(self):
        return projects.public(self.doc)["plan"][0]

    def test_setting_is_opt_in_and_target_is_still_blocked(self):
        self.st.pop("mosaic")
        self.assertEqual(self.result()["action"],"replace")
        for bad in (["unknown"],["b"],["a","a"],"a"):
            self.st["mosaic"]=bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                projects.clips_for(self.doc)

    def test_prefers_raw_face_over_crop_body_without_changing_analysis(self):
        self.shot.update(face_people=["a"],bodies=[body("a")],foreground_margin=.15)
        before=deepcopy(self.doc)
        c=self.result()
        self.assertEqual((c["action"],c["use"],c["mosaic_people"]),("mosaic","s",["a"]))
        self.assertFalse(c["mosaic_review"] or c["mosaic_full"])
        self.assertNotIn("crop",c)
        path,=c["mosaic"]
        self.assertLess(path[0][1],path[-1][1])
        for (_,x,y,w,h),(_,u,v,a,b) in zip(path,face(.15),strict=True):
            self.assertTrue(x<=u and y<=v and x+w>=u+a and y+h>=v+b and w<.3)
        self.assertEqual(self.doc,before)
        self.assertNotIn("tracks",projects.public(self.doc)["shots"][0])

    def test_main_picture_length_and_independent_audio(self):
        for mode in ("main","follow","mute"):
            clip,=projects.clips_for(self.doc,mode)
            self.assertEqual((clip["start"],clip["end"]),(3,4))
            self.assertTrue(clip["source"].endswith("primary.mp4"))
            self.assertEqual(clip["mosaic"],self.result()["mosaic"])
            if mode=="main":
                self.assertEqual(clip["audio"]["source"],clip["source"])
                self.assertEqual(clip["duration"],1.)
            elif mode=="mute":
                self.assertIsNone(clip["audio"])
            else:
                self.assertNotIn("audio",clip)
        self.st["edits"]={"s":{"mute":True}}
        self.assertIsNone(projects.clips_for(self.doc,"main")[0]["audio"])

    def test_multiple_people_and_harder_exclusion(self):
        self.st["blocked"].append("b")
        self.shot["people"].append("b")
        self.shot["tracks"]["b"]=face(.7)
        self.assertEqual(self.result()["use"],"t")
        self.st["mosaic"].append("b")
        self.assertEqual(len(self.result()["mosaic"]),2)
        self.st["edits"]={"s":{"exclude":True}}
        self.assertEqual(self.result()["action"],"replace")
        self.alt["people"]=["a"]
        self.assertEqual(self.result()["action"],"skip")
        with self.assertRaises(ValueError):
            projects.clips_for(self.doc)

    def test_original_can_still_be_manually_skipped_or_replaced(self):
        for key,action in (("t","replace"),("skip","skip")):
            self.st["overrides"]={"s":key}
            self.assertEqual(self.result()["action"],action)
            self.assertNotIn("mosaic",self.result())

    def test_does_not_consume_a_shared_backup(self):
        self.doc["shots"].insert(1,dict(self.shot,id="s2",start=4,end=5,exclude=True))
        plan=projects.public(self.doc)["plan"]
        self.assertEqual([c["use"] for c in plan],["s","t"])

    def test_no_location_and_unsupported_long_gaps_are_not_left_clear(self):
        for rows in ([], [[0,.1,.2,.3,.3],[.9,.6,.4,.2,.3]], [[0,.1,.1,2,.1]]):
            self.shot["tracks"]["a"]=rows
            c=self.result()
            self.assertTrue(c["mosaic_full"] and c["mosaic_review"])
            self.assertEqual(projects.clips_for(self.doc)[0]["mosaic"],[[[0,0,0,1,1]]])

    def test_body_binding_and_interrupted_face(self):
        self.shot.update(face_people=[],bodies=[body("c")],tracks={})
        self.assertEqual(self.result()["action"],"keep")
        self.st["bindings"]={"t":"a"}
        self.assertTrue(self.result()["mosaic_review"])
        self.assertFalse(self.result()["mosaic_full"])
        self.shot.update(face_people=["a"],tracks={"a":face(.15)[:2]})
        self.assertFalse(self.result()["mosaic_full"])
        self.assertTrue(self.result()["mosaic_review"])

    def test_long_outage_only_covers_unknown_part_of_a_supported_track(self):
        self.shot["end"]=6
        self.shot["tracks"]["a"]=[[t+1,*box] for t,*box in face(.15)]
        c=self.result()
        self.assertTrue(c["mosaic_partial"] and c["mosaic_review"])
        self.assertFalse(c["mosaic_full"])
        path,=c["mosaic"]
        self.assertEqual(path[0],[0,0,0,1,1])
        self.assertEqual(path[-1],[3,0,0,1,1])
        self.assertTrue(all(box[3]<.3 for box in path if 1<=box[0]<=1.9))
        self.assertTrue(all(a[0]<b[0] for a,b in zip(path,path[1:])))

    def test_ambiguous_tracks_are_shown_for_review(self):
        candidate=dict(body("c"),method="review",possible=["a"])
        self.shot.update(face_people=[],bodies=[candidate],tracks={})
        self.assertEqual(self.result()["mosaic_people"],["a"])
        self.assertTrue(self.result()["mosaic_review"])
        self.assertFalse(self.result()["mosaic_full"])
        self.st["bindings"]={"t":"c"}
        self.assertEqual(self.result()["action"],"keep")

    def test_a_different_restricted_person_cannot_be_cleared_by_another_mask(self):
        self.shot["return_risks"]=["b"]
        self.st["blocked"].append("b")
        self.assertEqual(self.result()["action"],"replace")
        self.st["edits"]={"s":{"cleared":["b"]}}
        self.assertEqual(self.result()["action"],"mosaic")

    def test_single_person_return_uses_continuous_face_fragments(self):
        self.shot["observed"]={"a":[r[0] for r in face(.15)]}
        s2=dict(self.shot,id="r",start=4,end=5,people=["b","c"],observed={},
                tracks={"b":face(.15)[:5],"c":face(.15)[5:]},
                view={"simultaneous":1},portrait_matches={"a":.6})
        self.doc["shots"].insert(1,s2)
        with patch("algorithms.optimization.mosaic._Views.similar",return_value=[self.shot]):
            c=projects.public(self.doc)["plan"][1]
        self.assertTrue(c["mosaic_review"])
        self.assertFalse(c["mosaic_full"])
        self.assertEqual(len(c["mosaic"][0]),10)
        self.assertEqual(s2["people"],["b","c"])

    def test_export_refuses_incomplete_mask_metadata(self):
        shots,plan=projects.decisions(self.doc)
        for changed in ({"mosaic":[]},{"mosaic_people":["b"]},{"action":"keep"}):
            with patch.object(projects,"decisions",return_value=(shots,[dict(plan[0],**changed)])):
                with self.assertRaises(ValueError):
                    projects.clips_for(self.doc)
