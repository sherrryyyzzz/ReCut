"""Clock, crop-safety and reaction sequence regressions, all synthetic."""
from configs import local
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from algorithms.detection.return_views import focus_gallery
from algorithms.optimization.plan import build_plan
from algorithms.video import engine
from backend import projects,playback
from tests.test_video import sample,quiet
from tests.test_real_direction import slot,alt


class FieldEdit(TestCase):
    def test_two_millisecond_error_does_not_steal_the_next_frame(self):
        with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as d:
            root=Path(d)
            (root/"thumbs").mkdir()
            path=sample(root/"sample.mp4",[((30,40,60),75)])
            windows=[dict(origin="a",start=.402,end=1.602,sync={}),
                     dict(origin="b",start=1.602,end=2.798,sync={})]
            shots=engine._scan(path,root,"video",None,quiet,windows=windows)
            self.assertEqual([(s["start"],s["end"]) for s in shots if "paired" in s],
                             [(.4,1.6),(1.6,2.8)])

    def test_reaction_duration_can_break_a_long_hold_without_overriding_a_pin(self):
        primary=[slot(str(i),"main",str(i),"v",3*i) for i in range(7)]
        options=[alt(cam+s["id"],s["id"],cam,3*i,rgb=light)
                 for i,s in enumerate(primary) for cam,light in [("a",90),("b",118)]]
        shots=primary+options
        for s in shots:
            s["reaction"]={"empty":True}
        # Equal image quality, identical framing inside each continuous take.
        pins={"0":"a0","6":"a6"}
        choices=build_plan(shots,["target"],pins)
        self.assertEqual(choices[0]["use"],"a0")
        self.assertEqual(choices[-1]["use"],"a6")
        self.assertTrue(any(c["use"].startswith("b") for c in choices))
        for s in options:
            if s["video"]=="b":
                s["people"]=["target"]
        self.assertTrue(all(c["use"].startswith("a") for c in build_plan(shots,["target"],pins)))

    def test_portrait_match_never_creates_a_crop_or_erases_people(self):
        doc=projects.make("test","sample")
        doc["people"]=[dict(id=k) for k in ("X","Y")]
        doc["settings"]["blocked"]=["X"]
        s=slot("m","main","m","a")
        s.update(people=["Y"],portrait_matches={"X":.78})
        doc["shots"]=[s,alt("b","m","other")]
        shots,plan=projects.decisions(doc)
        self.assertEqual(shots[0]["guard_reason"],"portrait")
        self.assertEqual(shots[0]["people"],["Y"])
        self.assertEqual(plan[0]["action"],"replace")
        self.assertFalse(plan[0]["can_crop"])
        self.assertNotIn("guard",doc["shots"][0])

    def test_gallery_order_does_not_change_scope(self):
        doc=projects.make("test","sample")
        doc["people"]=[dict(id=str(n)) for n in range(25)]
        times=[0,.2,.4,.6,.8,1.]
        for key in ("0","1","2"):
            s=dict(role="main",observed={key:times},tracks={key:[[t,.3,.4,.2,.3] for t in times]},
                   people=[key],view={"simultaneous":1})
            if key=="2":s["return_risks"]=["1"]
            doc["shots"].append(s)
        focus_gallery(doc)
        self.assertEqual([p["id"] for p in doc["people"] if not p["secondary"]],["0","1"])
        self.assertEqual(len(doc["people"]),25)
        self.assertEqual(doc["shots"][-1]["people"],["2"])

    def test_main_mix_preview_uses_project_local_proxy_for_both_tracks(self):
        with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as d:
            folder=Path(d)
            doc=projects.make("ab"*8,"test")
            doc.update(rev=1,preview_audio="main")
            doc["people"]=[dict(id="target")]
            doc["settings"]["blocked"]=["target"]
            doc["shots"]=[slot("m","main","m","a"),alt("n","m","b")]
            doc["videos"]=[dict(id=v,source=v+".orig",proxy=v+".view") for v in ["a","b"]]
            with patch.object(playback,"PROJECTS",folder),patch.object(projects,"PROJECTS",folder), \
                 patch.object(projects,"get",return_value=doc),patch.object(playback,"export_video") as export:
                playback.screen(doc,quiet)
                c=export.call_args.args[0][0]
                self.assertEqual(Path(c["source"]).name,"b.view")
                self.assertEqual(Path(c["audio"]["source"]).name,"a.view")
