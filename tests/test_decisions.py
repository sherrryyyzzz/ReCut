"""Regression tests across planning, public data and independent export tracks."""
import unittest
from backend import projects
from algorithms.optimization.plan import build_plan


class DecisionTests(unittest.TestCase):
    def setUp(self):
        doc = projects.make("edge", "fixture")
        doc["videos"] = [{"id":"main","source":"main.mp4"}, {"id":"alt","source":"alt.mp4"}]
        doc["people"] = [dict(id="p", name="p")]
        doc["shots"] = [
            dict(id="m", video="main", role="main", start=2, end=5, exclude=False,
                 people=["p"], event="开场", tracks={"p":[[i/2,.05+i*.005,.1,.09,.2] for i in range(6)]}),
            dict(id="a", video="alt", role="alt", start=4, end=6.5, exclude=False,
                 people=[], event="开场"),
        ]
        doc["settings"]["blocked"]=["p"]
        self.doc = doc
        self.state = doc["settings"]

    def test_crop_must_be_eligible_and_selected(self):
        public=projects.public(self.doc)
        self.assertEqual(public["plan"][0]["action"],"replace")
        self.assertTrue(public["plan"][0]["can_crop"])
        self.assertNotIn("tracks", public["shots"][0])
        self.state["overrides"]["m"]="crop"
        self.assertEqual(projects.clips_for(self.doc)[0]["crop"]["side"],"left")
        self.state["edits"]["m"]={"exclude": True}
        with self.assertRaises(ValueError): projects.clips_for(self.doc)
        self.state["edits"]={}
        self.doc["shots"][0]["tracks"]["p"].pop()
        with self.assertRaises(ValueError): projects.clips_for(self.doc)

    def test_main_voice_range_and_per_shot_silence(self):
        clip=projects.clips_for(self.doc,"main")[0]
        self.assertEqual((clip["start"],clip["end"],clip["duration"]),(4,6.5,3))
        self.assertEqual((clip["audio"]["start"],clip["audio"]["end"]),(2,5))
        self.assertNotEqual(clip["source"],clip["audio"]["source"])
        self.assertNotIn("audio",projects.clips_for(self.doc,"follow")[0])
        self.assertIsNone(projects.clips_for(self.doc,"mute")[0]["audio"])
        for mode in ("mute","follow"):
            aligned=projects.clips_for(self.doc,mode,True)[0]
            self.assertEqual(aligned["duration"],3)
            self.assertEqual(aligned["end"]-aligned["start"],2.5)
            self.assertNotIn("duration",projects.clips_for(self.doc,mode,False)[0])
        self.state["edits"]={"m":{"mute":True}}
        for mode in ("follow","main"):
            self.assertIsNone(projects.clips_for(self.doc,mode)[0]["audio"])
        self.state["edits"]={"m":{"exclude":True}}
        self.assertIsNone(projects.clips_for(self.doc,"main")[0]["audio"])

    def test_boundary_preference_when_durations_are_identical(self):
        black,white=[0]*144,[255]*144
        left=dict(self.doc["shots"][0],id="left",people=[],head=black,tail=white)
        dark=dict(self.doc["shots"][1],id="dark",head=black)
        light=dict(dark,id="light",head=white)
        result=build_plan([left,self.doc["shots"][0],dark,light],["p"],{})
        self.assertEqual(result[1]["use"],"light")
        self.assertGreater(result[1]["candidates"][0]["score"],result[1]["candidates"][1]["score"])

    def test_no_fallback_to_blocked_source_when_everything_skipped(self):
        self.state["overrides"]["m"]="skip"
        with self.assertRaisesRegex(ValueError,"没有可导出"):
            projects.clips_for(self.doc,"main")
