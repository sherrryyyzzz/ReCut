import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from configs import local
from algorithms.optimization.angles import CameraView
from algorithms.optimization.plan import build_plan
from algorithms.detection.reid import Tracklet, _portrait
from algorithms.detection.portrait_links import repair_portraits
from backend import projects,playback
from backend.identities import flag_distant_groups


def slot(key,role,event,cam,t=0,quality=90,rgb=90):
    return dict(id=key,role=role,video=cam,event=event,auto_event=event,start=t,end=t+3,
                people=["target"] if role=="main" else [],exclude=False,
                head=[rgb]*144,tail=[rgb]*144,
                view=dict(usable=quality,stability=90,face=80,cuts=0,simultaneous=1))


def alt(key,parent,cam,t=0,quality=90,rgb=90):
    return dict(slot(key,"alt",parent,cam,t,quality,rgb),paired=parent,sync={"score":95})


class Direction(unittest.TestCase):
    def test_usable_picture_beats_black_and_unstable(self):
        dim=CameraView()
        normal=CameraView()
        rng=np.random.default_rng(10)
        frame=rng.integers(40,210,(90,160,3),dtype=np.uint8)
        for i in range(10):
            dim.add(np.zeros_like(frame),i*.2,{},False)
            normal.add(frame,i*.2,{},False)
        self.assertGreater(normal.result()["usable"],dim.result()["usable"])
        main=slot("m","main","m","A")
        a,b=alt("a","m","B"),alt("b","m","C")
        a["view"]=dim.result()
        b["view"]=normal.result()
        self.assertEqual(build_plan([main,a,b],["target"],{})[0]["use"],"b")
        b["people"]=["target"]
        self.assertEqual(build_plan([main,a,b],["target"],{})[0]["use"],"a")

    def test_joint_sequence_respects_manual_pins_and_block(self):
        m,n=slot("m","main","m","A"),slot("n","main","n","A",3)
        a,b=alt("a","m","B"),alt("b","m","C",rgb=215)
        c,d=alt("c","n","C",3,91,215),alt("d","n","B",3,90)
        data=[m,n,a,b,c,d]
        chosen=lambda pins:[p["use"] for p in build_plan(data,["target"],pins)]
        self.assertIn(chosen({}),[["a","d"],["b","c"]])
        self.assertEqual(chosen({"m":"a"}),["a","d"])
        self.assertEqual(chosen({"n":"c"}),["b","c"])
        b["people"]=["target"]
        self.assertEqual(chosen({"n":"c"}),["a","c"])
        self.assertEqual(chosen({"n":"skip"}),["a",None])

    def test_far_group_is_risk_not_an_identity(self):
        doc=projects.make("f"*16,"远景")
        s=slot("m","main","m","A")
        s["view"]["simultaneous"]=2
        s["people"]=["left","right"]
        doc["shots"]=[s,alt("a","m","B")]
        doc["people"]=[dict(id=k) for k in ["left","right","target","other"]]
        flag_distant_groups(doc,{"left","right"})
        self.assertEqual(projects.decisions(doc)[1][0]["action"],"keep")
        doc["settings"]["blocked"]=["target"]
        shots,plan=projects.decisions(doc)
        self.assertTrue(shots[0]["guard"])
        self.assertNotIn("target",shots[0]["people"])
        self.assertEqual(plan[0]["action"],"replace")
        doc["settings"]["edits"]={"m":{"cleared":["target"]}}
        self.assertEqual(projects.decisions(doc)[1][0]["action"],"keep")
        doc["settings"]["blocked"].append("other")
        self.assertEqual(projects.decisions(doc)[1][0]["action"],"replace")
        doc["settings"]["edits"]["m"].update(people=["target"],cleared=["target","other"])
        self.assertEqual(projects.decisions(doc)[1][0]["action"],"replace")

    def test_truncated_torso_requires_repeated_direct_faces(self):
        s=dict(face_people=["p1"],tracks={"p1":[[t,.38,.30,.18,.25] for t in (0,.2,.4)]},
               observed={"p1":[0,.2,.4]})
        t=Tracklet("track_1",s,rows=[[.2,.23,.2,.49,.8]])
        self.assertTrue(_portrait(t))
        s["face_people"].append("p2")
        self.assertFalse(_portrait(t))
        s["face_people"].pop()
        s["observed"]["p1"]=[0]
        self.assertFalse(_portrait(t))

    def test_short_return_requires_singleton_and_both_visual_edges(self):
        def face(t):
            return [t,.35,.30,.25,.36]
        shot=dict(video="v",people=["a","b"],start=0,
                  view={"simultaneous":1,"cuts":0},
                  support={"a":[[0,.4],[.8,None]],"b":[[.4,.8]]},
                  incomplete={"a":True,"b":True},
                  tracks={"a":[face(0),face(.36),face(.8),face(1)],"b":[face(.4),face(.76)]},
                  observed={"a":[0,.2,.8,1.],"b":[.4,.6]})
        doc={"people":[{"id":"a"},{"id":"b"}],"shots":[shot,dict(people=["a"])],
             "videos":[{"id":"v","proxy":"proxy/v.mp4"}]}
        module="algorithms.detection.portrait_links"
        with patch(module+".cv2.VideoCapture") as decoder,patch(module+"._same_patch") as check:
            decoder.return_value.isOpened.return_value=True
            shot["view"]["simultaneous"]=2
            repair_portraits(doc,local.CACHE,None)
            decoder.assert_not_called()
            shot["view"]["simultaneous"]=1
            check.side_effect=[True,False,True,True]
            repair_portraits(doc,local.CACHE,None)
            self.assertEqual(shot["people"],["a","b"])
            repair_portraits(doc,local.CACHE,None)
            self.assertEqual(shot["people"],["a"])
            self.assertEqual(len(shot["tracks"]["a"]),6)
            self.assertTrue(shot["incomplete"]["a"])
            self.assertTrue(decoder.return_value.release.called)

    def test_playback_is_revision_bound_and_preserves_silence(self):
        with TemporaryDirectory(dir=local.CACHE/"temp") as tmp:
            dst=Path(tmp)
            doc=projects.make("d"*16,"preview")
            doc["rev"]=2
            doc["videos"]=[dict(id="v",source="raw/raw.mp4",proxy="proxy/v.mp4")]
            doc["shots"]=[dict(slot("m","main","m","v"),mute=True)]
            def render(clips,target,progress):
                self.assertIsNone(clips[0]["audio"])
                self.assertTrue(clips[0]["source"].endswith("v.mp4"))
                target.parent.mkdir(parents=True,exist_ok=True)
                target.touch()
            with patch.object(playback,"PROJECTS",dst),patch.object(projects,"PROJECTS",dst), \
                 patch.object(projects,"get",return_value=doc),patch.object(playback,"export_video",side_effect=render) as encoder:
                self.assertEqual(playback.screen(doc,lambda *args:None)["rev"],2)
                playback.screen(doc,lambda *args:None)
                self.assertEqual(encoder.call_count,1)
                self.assertTrue(playback.screen(dict(doc,rev=1),lambda *args:None)["stale"])
