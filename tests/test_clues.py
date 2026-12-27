"""Project settings, cross-cut timing and second-pass safeguards."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from configs.local import ROOT
from algorithms.video import clues
from backend import privacy, projects
from tests.test_video import sample, quiet


def finding(pid, start, end, **extra):
    return dict(pid=pid,start=start,end=end,score=.76,reason="风险类型",reliable=True,**extra)


class CueTests(unittest.TestCase):
    def setUp(self):
        self.doc=projects.make("test","test")
        self.doc["settings"].update(labels={"m1":"小林","m2":"旁人"},blocked=["m1"],
            keywords=["全片关键词"],
            clues={"m1":dict(words=["编号42"],samples=[dict(video="v",start=2.5,end=5.1)]),
                   "m2":dict(words=["私人简称"],samples=[])})
        self.doc["videos"]=[dict(id="v",duration=6,audio=True,source="raw/v.mp4")]
        self.doc["shots"]=[dict(id="a",start=5,end=7)]
        self.plan=[dict(id="skip",use=None,action="skip"),dict(id="a",use="alt",action="replace"),
                   dict(id="b",use="b",action="keep")]
        self.clips=[dict(start=5,end=9,duration=2),dict(start=0,end=1)]
        self.hit=finding("m1",1.5,2.5)
        self.word=finding("",.2,.6,at=.4,box=[.2,.2,.5,.4])
        self.folder=ROOT/"cache/temp"

    def test_project_keywords_but_only_blocked_aliases_and_times(self):
        keys,samples=clues.inputs(self.doc,self.folder)
        self.assertEqual(keys,{"":["全片关键词"],"m1":["编号42","小林"]})
        self.assertEqual(samples,{"m1":[(self.folder/"raw/v.mp4",2.5,5.1)]})

    def test_profiles_reject_unregistered_person_missing_audio_and_out_of_range(self):
        validate=lambda:clues.validate_clues(self.doc,{"m1","m2"})
        validate()
        with self.assertRaises(ValueError):
            clues.validate_clues(self.doc,{"m2"})
        self.doc["videos"][0]["audio"]=False
        with self.assertRaises(ValueError):validate()
        self.doc["videos"][0]["audio"]=True
        for samples in [[dict(video="v",start=3,end=7)],[dict(video="../v",start=0,end=2)],
                        [dict(video="v",start=.2,end=2)],[dict(video="v",start=2,end=5)]*2]:
            self.doc["settings"]["clues"]["m1"]["samples"]=samples
            with self.assertRaises(ValueError):validate()
        self.doc["settings"]["clues"]={}
        self.doc["settings"]["keywords"]=["   "]
        with self.assertRaises(ValueError):validate()

    def run_scan(self,mode="main",voice=None,text=None):
        base=dict(status="no_match",frames=90,checked=90,events=[],warnings=[],
                  requires_review=False,audio=mode!="mute")
        voice=voice or dict(events=[self.hit],coverage={"m1":True},warnings=[])
        text=text or dict(events=[self.word],checked=17,warnings=[])
        with patch.object(clues,"_text",side_effect=[text]),patch.object(clues,"_voice",side_effect=[voice]) as speaker:
            clues.augment(base,self.folder/"unused.mp4",self.doc,self.folder,
                          self.plan,self.clips,mode,quiet)
            if mode=="mute":speaker.assert_not_called()
        return base

    def test_replaced_picture_and_original_audio_map_to_different_sources(self):
        audit=self.run_scan()
        self.assertEqual(audit["status"],"findings")
        self.assertTrue(audit["requires_review"])
        t,v=audit["events"]
        self.assertEqual((t["id"],t["kind"],t["shot"],t["frame"]),(1,"text","alt",12))
        self.assertAlmostEqual(t["source_pos"],25/30,5)
        self.assertEqual((v["id"],v["kind"],v["shot"],v["origins"]),(2,"voice","a",["a","b"]))
        self.assertAlmostEqual(v["source_pos"],45.5/30,5)
        other=self.run_scan(mode="follow")["events"][1]
        self.assertEqual(other["shot"],"alt")
        self.assertAlmostEqual(other["source_pos"],91/30,5)
        self.assertNotIn("小林",json.dumps(audit,ensure_ascii=False))

    def test_adjust_only_matched_voice_with_valid_overlapping_interval(self):
        base=dict(id=3,kind="voice",start=2,end=4,at=2)
        item=base.copy()
        privacy._apply_ranges([item],[dict(id=3,start=2.1,end=4.3)],5)
        self.assertEqual((item["start"],item["at"],item["end"]),(2.1,2.1,4.3))
        for key,a,b in [(3,4,5),(3,-1,3),(3,2,5.1),(3,3,3),(4,2,4),(5,2,3)]:
            with self.assertRaises(ValueError):
                privacy._apply_ranges([base,dict(id=4,kind="text")],[dict(id=key,start=a,end=b)],5)

    def test_lead_in_uses_the_correct_clock_for_voice_and_text(self):
        self.doc["shots"] = [dict(id="a", start=5., end=6.8), dict(id="b", start=6.8, end=8.),
                             dict(id="prior", start=9.02, end=10.8), dict(id="take", start=10.8, end=12.)]
        self.plan = [dict(id="a", use="a", action="keep"),
                     dict(id="b", use="take", action="replace", lead_in=.8, lead_shot="prior")]
        self.clips = [dict(start=5., end=6., duration=1.), dict(start=10., end=12., duration=2.)]
        self.word.update(start=1.1, end=1.5, at=1.2)
        text, voice = self.run_scan()["events"]
        self.assertEqual((text["shot"], text["origin"]), ("prior", "a"))
        self.assertAlmostEqual(text["source_pos"], 36.5/30-.02, 5)
        self.assertEqual((voice["shot"], voice["origins"]), ("a", ["a","b"]))
        self.assertAlmostEqual(voice["source_pos"], 45.5/30, 5)
        follow = self.run_scan(mode="follow")["events"][1]
        self.assertEqual(follow["shot"], "prior")
        self.assertAlmostEqual(follow["source_pos"], 45.5/30-.02, 5)
        for t, expected, offset in ((.5, "a", 0.), (1.8,"b",1.8), (2.2,"b",1.8)):
            self.hit.update(start=t, end=t+.1)
            event = next(e for e in self.run_scan()["events"] if e["kind"]=="voice")
            self.assertEqual((event["shot"], event["origins"]), (expected, [expected]))
            self.assertAlmostEqual(event["source_pos"], t+.5/30-offset, 5)

    def test_multiple_angles_keep_offsets_for_main_audio_and_text(self):
        self.plan = [dict(id="a", use="alt", action="replace",
                          candidates=[dict(id="alt"),dict(id="other")],
                          angles=[dict(use="alt", start=0., end=1.),
                                  dict(use="other", start=1., end=3.)])]
        self.clips = [dict(start=8., end=9.), dict(start=16., end=18.)]
        self.word.update(start=1.1, end=1.5, at=1.2)
        text, voice = self.run_scan()["events"]
        self.assertEqual((text["shot"], voice["shot"], voice["origins"]), ("other", "a", ["a"]))
        self.assertAlmostEqual(text["source_pos"], 36.5/30, 5)
        self.assertAlmostEqual(voice["source_pos"], 45.5/30, 5)

    def test_muted_track_skips_speaker_but_keeps_ocr(self):
        audit=self.run_scan(mode="mute")
        self.assertEqual(audit["voice"]["status"],"silent")
        self.assertEqual([x["kind"] for x in audit["events"]],["text"])

    def test_missing_speaker_coverage_prevents_clean_pass(self):
        self.doc["settings"]["clues"]={}
        audit=self.run_scan(text=dict(events=[],checked=15,warnings=[]))
        self.assertTrue(audit["requires_review"])
        self.assertEqual(audit["voice"]["coverage"],{"m1":False})
        self.assertEqual(audit["status"],"limited")

    def test_independent_failures_do_not_erase_other_evidence(self):
        with self.assertLogs("recut",level="ERROR"):
            for options,remaining in [({"voice":ValueError()},"text"),({"text":ValueError()},"voice"),
                                      ({"text":dict(events=[dict(self.word,box=[-1,0,1,1])],checked=6,warnings=[])},"voice")]:
                audit=self.run_scan(**options)
                self.assertEqual(audit["status"],"incomplete")
                self.assertTrue(audit["requires_review"])
                self.assertEqual([e["kind"] for e in audit["events"]],[remaining])

    def test_protection_validates_report_and_rescans_the_exact_new_file(self):
        with tempfile.TemporaryDirectory(dir=self.folder) as scratch:
            base=Path(scratch)
            d=projects.make("sample","sample")
            d["rev"]=7
            video=sample(base/"input.mp4",[((232,217,125),30)],fps=30)
            d["videos"]=[dict(id="v",role="main",source=str(video))]
            d["shots"]=[dict(id="m",start=0,end=1,role="main",people=[],exclude=False,event="",video="v")]
            output=base/"output"
            output.mkdir()
            first=dict(events=[self.word],warnings=[],checked=6)
            done=dict(events=[],warnings=[],checked=6)
            with patch.object(privacy,"PROJECTS",base),patch.object(privacy,"OUT",output), \
                 patch.object(projects,"get",return_value=d),patch.object(clues,"_text",side_effect=[first,done]):
                result=privacy.render(d,"mute",False,False,None,False,[],quiet)
                self.assertEqual(result["audit"]["status"],"findings")
                self.assertNotIn("filename",result)
                for token,ids in [("0"*24,[1]),(result["report"],[]),(result["report"],[2]),(result["report"],[1,1])]:
                    with self.assertRaises(ValueError):privacy.protect(d,token,ids,quiet)
                original=privacy._path(d,result)
                data=original.read_bytes()
                original.write_bytes(data+b"changed")
                with self.assertRaises(ValueError):privacy.protect(d,result["report"],[1],quiet)
                original.write_bytes(data)
                with patch("algorithms.video.sanitize.sanitize",side_effect=ValueError("broken")):
                    with self.assertRaises(ValueError):privacy.protect(d,result["report"],[1],quiet)
                self.assertEqual(privacy.latest(d),result)
                second=privacy.protect(d,result["report"],[1],quiet)
                self.assertNotEqual(result["draft"],second["draft"])
                self.assertNotEqual(result["report"],second["report"])
                self.assertEqual(second["changes"],{"text":1})
                self.assertTrue(second["audit"]["requires_review"])
                self.assertFalse(second["audit"]["events"])
                with self.assertRaises(ValueError):privacy.protect(d,result["report"],[1],quiet)
                with self.assertRaises(ValueError):privacy.render(d,"mute",False,False,second["draft"],False,[],quiet)
                self.assertFalse(list(output.iterdir()))
                reviewed=privacy._path(d,second).read_bytes()
                saved=privacy.render(d,"mute",False,False,second["draft"],True,[],quiet)
                self.assertEqual((output/saved["filename"]).read_bytes(),reviewed)
                self.assertNotEqual(data,reviewed)
