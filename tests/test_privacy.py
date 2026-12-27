"""Post-render decoding and result publication, using disposable local videos."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from algorithms.video import privacy as scanner
from backend import identities, privacy, projects
from tests.test_video import sample, quiet
from configs.local import ROOT


class FakeGallery:
    coverage = {"p1":["face","body"]}
    warnings = []

    def __init__(self, *args):
        self.frame=-1

    def scan(self, frame):
        self.frame+=1
        i=self.frame
        if i not in (3,4,5,17,19,20,21):return []
        return [dict(pid="p1",kind="face" if i==4 else "body",score=.87,
                     reliable=i==4,reason="test",box=[.1,.2,.2,.6])]


class PrivacyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=TemporaryDirectory(dir=ROOT/"cache/temp")
        cls.base=Path(cls.temp.name)
        cls.path=sample(cls.base/"test.mp4",[((22,33,44),30)],fps=30)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.doc=projects.make("test","test")
        self.doc["settings"]["blocked"]=["p1"]
        self.plan=[dict(id="a",use=None,action="skip"),dict(id="b",use="alt",action="replace"),
                   dict(id="c",use="c",action="crop")]
        self.clips=[dict(start=1,end=2,duration=2/3),dict(start=0,end=1/3)]

    def inspect(self,factory):
        return scanner.inspect_video(self.path,self.doc,self.base,self.plan,self.clips,quiet,factory)

    def test_real_mp4_decoded_all_frames_events_split_at_cut(self):
        report=self.inspect(FakeGallery)
        self.assertEqual((report["frames"],report["checked"]),(30,30))
        self.assertTrue(report["requires_review"])
        self.assertFalse(report["audio"])
        a,b,c=report["events"]
        self.assertEqual((a["origin"],a["shot"],a["frame"],a["count"]),("b","alt",4,3))
        self.assertAlmostEqual(a["source_pos"],4.5/20)
        self.assertEqual((b["start_frame"],b["last"],b["count"]),(17,19,2))
        self.assertEqual((c["origin"],c["start_frame"],c["count"]),("c",20,2))
        self.assertTrue(a["reliable"])
        json.dumps(report,allow_nan=False)

    def test_disallow_wrong_frame_count_and_clock(self):
        self.clips[-1]["end"]=1.
        with self.assertRaises(ValueError):self.inspect(FakeGallery)
        self.plan.pop()
        with self.assertRaises(ValueError):self.inspect(FakeGallery)

    def test_borrowed_frames_use_prior_alternate_and_split_adjacent_sightings(self):
        self.doc["shots"] = [dict(id="left", start=2., end=2.+20/30),
                             dict(id="lead", start=3., end=3.+20/30),
                             dict(id="right", start=2.+20/30, end=3.),
                             dict(id="take", start=3.+20/30, end=4.)]
        self.plan = [dict(id="left", use="left", action="keep"),
                     dict(id="right", use="take", action="replace", lead_in=.2, lead_shot="lead")]
        self.clips = [dict(start=2., end=2.+14/30), dict(start=3.+14/30, end=4.)]
        # The screening verifier still compares each original clip as a unit.
        self.assertEqual(len(scanner.frame_map(self.plan, self.clips)), 2)
        events = self.inspect(FakeGallery)["events"]
        self.assertEqual([(e["origin"], e["shot"], e["frame"]) for e in events],
                         [("left","left",4), ("left","lead",17), ("right","take",20)])
        self.assertAlmostEqual(events[1]["source_pos"], 17.5/30, 5)
        self.assertAlmostEqual(events[2]["source_pos"], .5/30, 5)

    def test_partial_reference_is_not_a_clean_result(self):
        class Partial(FakeGallery):
            coverage={"p1":["body"]}
            def scan(self,frame):return []
        report=self.inspect(Partial)
        self.assertEqual(report["status"],"limited")
        self.assertTrue(report["warnings"])
        self.assertTrue(report["requires_review"])

    def test_mosaic_keeps_human_review_even_without_matching_frames(self):
        class Clean(FakeGallery):
            def scan(self,frame):return []
        self.plan[-1].update(action="mosaic",mosaic_review=True,mosaic_full=True)
        report=self.inspect(Clean)
        self.assertEqual(report["events"],[])
        self.assertTrue(report["requires_review"])
        self.assertTrue(any("第 3 段全画面打码" in s for s in report["warnings"]))

    def test_missing_reference_is_not_a_pass(self):
        class Missing(FakeGallery):
            coverage={"p1":[]}
        r=self.inspect(Missing)
        self.assertEqual((r["status"],r["checked"],r["missing"]),("limited",0,["p1"]))
        self.assertTrue(r["requires_review"])

    def test_no_target_and_animation_are_explicit(self):
        self.doc["id"]="demo"
        r=self.inspect(FakeGallery)
        self.assertEqual((r["status"],r["checked"]),("illustration",0))
        self.doc["settings"]["blocked"]=[]
        r=self.inspect(FakeGallery)
        self.assertEqual((r["status"],r["frames"]),("no_targets",30))

    def test_failure_after_first_detection_keeps_evidence(self):
        class Stops(FakeGallery):
            def scan(self,frame):
                if self.frame==6: raise RuntimeError("test failure")
                return super().scan(frame)
        with self.assertLogs("recut",level="ERROR"):
            r=self.inspect(Stops)
        self.assertEqual((r["status"],r["checked"],r["frames"]),("incomplete",7,30))
        self.assertEqual(r["events"][0]["count"],3)
        self.assertTrue(r["requires_review"])

    def test_stage_approval_publication_and_rescan(self):
        root=self.base/"staging"
        out=root/"output"
        out.mkdir(parents=True)
        d=self.doc
        d["people"]=[{"id":"p1","name":"test"}]
        d["videos"]=[{"id":"v1","role":"main","source":str(self.path)}]
        d["shots"]=[dict(id="m",role="main",video="v1",start=0,end=1,people=[],event="",exclude=False)]
        d["rev"]=1
        with patch.object(privacy,"PROJECTS",root),patch.object(privacy,"OUT",out), \
             patch.object(projects,"get",return_value=d), \
             patch("algorithms.detection.audit_models.AuditModels",FakeGallery):
            def render(token=None,approve=False,reviewed=()):
                return privacy.render(d,"mute",False,False,token,approve,reviewed,quiet)
            first=render()
            self.assertNotIn("filename",first)
            self.assertEqual(list(out.iterdir()),[])
            self.assertEqual(first,privacy.latest(d))
            token=first["draft"]
            with self.assertRaises(ValueError): render(token,True,[1])
            with self.assertRaises(ValueError): render(token,False,[1,2])
            second=render(token,True,[1,2])
            self.assertTrue(second["approved"])
            self.assertNotIn("draft",second)
            path=out/second["filename"]
            old=path.read_bytes()
            replay=privacy.rescan(d,second["filename"],quiet)
            self.assertEqual(old,path.read_bytes())
            self.assertEqual(second["audit"],replay["audit"])
            with self.assertRaises(ValueError):render(token,True,[1,2])
            path.write_bytes(old+b"tamper")
            with self.assertRaises(ValueError):privacy.latest(d)
            d["rev"]+=1
            self.assertIsNone(privacy.latest(d))

    def test_stale_report_and_modified_draft_cannot_be_published(self):
        d=self.doc
        root=self.base/"stale"
        folder=root/"test"/"draft"
        folder.mkdir(parents=True)
        with patch.object(privacy,"PROJECTS",root),patch.object(privacy,"OUT",root):
            record={"draft":"f"*24,"rev":1,"align":False,"mode":"mute","digest":"stale"}
            privacy._path(d,record).write_bytes(b"not reviewed")
            with self.assertRaises(ValueError): privacy._publish(d,record)
            self.assertEqual(list(root.glob("*.mp4")),[])
            self.assertEqual(list(root.glob("*.part")),[])


class ReviewChoicesTest(unittest.TestCase):
    def setUp(self):
        def item(key, pid, start):
            return dict(id=key,person=pid,method="new",path=dict(points=[],support=[[start,start+.5]]))
        a,b,c=item("ta","a",0),item("tb","b",1),item("tc","c",2)
        c.update(method="review",possible=["a","b"],reference="ta",
                 choices=[dict(candidate="a",reference="ta"),dict(candidate="b",reference="tb")])
        self.shots=[dict(id="s",face_people=[],tracks={},incomplete={},start=0,end=3,bodies=[a,b,c])]
        self.state={"bindings":{},"dismissed":{},"blocked":["b"],"edits":{}}

    def run_check(self):
        shots=deepcopy(self.shots)
        identities.resolve(shots,self.state,{"a","b","c","d"})
        return shots[0].get("hold",[])

    def test_reject_first_does_not_release_blocked_second(self):
        self.assertEqual(self.run_check(),["tc"])
        self.state["dismissed"]={"tc":["ta"]}
        self.assertEqual(self.run_check(),["tc"])
        self.state["dismissed"]={"tc":["tb"]}
        self.assertEqual(self.run_check(),[])

    def test_candidate_renamed_to_restricted_identity(self):
        self.state.update(bindings={"tb":"d"},blocked=["d"])
        self.assertEqual(self.run_check(),["tc"])

    def test_invalid_dismissal_rejected(self):
        for bad in (["ta","tb"],["unknown"],["ta","ta"]):
            self.state["dismissed"]={"tc":bad}
            with self.assertRaises(ValueError):self.run_check()
