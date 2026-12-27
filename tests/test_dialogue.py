"""Synchronized dialogue decisions with synthetic timelines and no face models."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from algorithms.optimization import dialogue as director
from algorithms.video.privacy import frame_map
from backend import projects


def conversation():
    doc = projects.make("fixture","conversation")
    doc["settings"].update(blocked=["guest"])
    doc["people"] = [dict(id=person) for person in ("guest","left","right")]
    for camera in ("guest","left","right"):
        main = camera=="guest"
        role = "main" if main else "alt"
        doc["videos"].append(dict(id=camera, source=camera+".mp4", role=role))
        for n in range(3):
            doc["shots"].append(dict(
                id=camera+str(n), role=role, video=camera, people=[camera],
                exclude=False, start=8.*n, end=8.*n+8., event=str(n), auto_event=str(n),
                view=dict(face=90,usable=90,cuts=0,simultaneous=1),
                **({} if main else dict(paired="guest"+str(n),
                                        sync=dict(method="audio",offset=0.,score=98)))))
    return doc


def cues(doc, speak):
    result = {}
    for s in doc["shots"]:
        samples = []
        for k in range(10):
            time = s["start"]+(k+.5)*.8
            person = s["video"]
            samples.append(dict(start=k*.8,end=(k+1)*.8,confidence=1.,voice=1.,
                speech=.9 if speak(time)==person else .02,
                reaction=.90 if 7.<time<10. and person=="right" else .02))
        result[s["id"]] = dict(windows=samples)
    return result


class DirectConversation(TestCase):
    def setUp(self):
        self.doc = conversation()
        self.original = deepcopy(self.doc)
        self.signal = self.enterContext(patch.object(director.dialogue_signal, "extract"))
        self.voice = self.enterContext(patch.object(director.speech_cuts, "_voice_track",
                                                   return_value=bytes([1]*1200)))
        self.signal.return_value = cues(self.doc,lambda t:"left" if t<5.6 or t>=12.8 else "right")

    def test_subcuts_switch_around_turns_and_keep_entire_audio_clock(self):
        shots,rows = projects.decisions(self.doc)
        clips = projects.clips_for(self.doc, "main")
        self.assertEqual(self.doc,self.original)
        self.assertGreater(len(clips),len(rows))
        self.assertEqual(len(frame_map(rows,clips)),len(clips))
        self.assertEqual(frame_map(rows,clips)[-1]["end"],720)
        def camera(t):
            return next(Path(c["source"]).stem for c in clips if c["start"]<=t<c["end"])
        self.assertEqual([camera(t) for t in (3.,7.,11.,14.)],["left","right","right","left"])
        cursor = 0.
        for c in clips:
            self.assertAlmostEqual(c["audio"]["start"],cursor)
            self.assertEqual(Path(c["audio"]["source"]).stem,"guest")
            self.assertAlmostEqual(c["start"],cursor)
            cursor += c["duration"]
            self.assertAlmostEqual(cursor,c["end"])
            self.assertNotIn("mosaic",c)
        self.assertEqual(cursor,24.)
        self.assertTrue(all(c["audio"] is None for c in projects.clips_for(self.doc,"mute")))
        self.assertAlmostEqual(projects.public(self.doc)["continuity"]["duration_after"],24.)

    def test_uses_listener_during_very_long_turn(self):
        self.signal.return_value = cues(self.doc,lambda t:"left")
        rows = projects.clips_for(self.doc,"main")
        response = sum(c["duration"] for c in rows if Path(c["source"]).stem=="right")
        self.assertGreaterEqual(response,2.-.001)
        self.assertLess(response,8.)
        self.assertTrue(any(c["start"]<10 and c["end"]>7 and Path(c["source"]).stem=="right" for c in rows))

    def test_saved_pins_and_unresolved_views_are_final(self):
        self.doc["settings"]["overrides"] = {"guest0":"right0"}
        self.doc["shots"][7]["people"].append("guest")
        rows = projects.decisions(self.doc)[1]
        self.assertEqual([r["use"] for r in rows[:2]],["right0","left1"])
        self.assertTrue(all("angles" not in r for r in rows))
        self.signal.assert_not_called()

    def test_no_evidence_preserves_baseline(self):
        self.signal.return_value = {}
        baseline = projects.decisions(self.doc)[1]
        self.signal.return_value = cues(self.doc,lambda t:None)
        self.assertEqual(projects.decisions(self.doc)[1],baseline)
        self.voice.return_value = None
        self.assertTrue(all("angles" not in r for r in projects.decisions(self.doc)[1]))

    def test_local_voice_support_respects_changed_speaker_and_silence(self):
        infer = director.dialogue_turns.infer
        data = [(n*.8+.4,{"left":left,"right":right})
                for n,(left,right) in enumerate(((.8,0),(0.,0),(.4,.1),
                                                 (0,.7),(0,.2),(.9,0)))]
        same = np.zeros((6,6))
        same[:3,:3] = same[3:5,3:5] = .6
        np.fill_diagonal(same[:5,:5],1.)
        self.assertEqual(infer(data,same),{0:"left",1:"left",2:"left",3:"right",4:"right"})
        self.assertEqual(infer(data,None),{})
        self.assertEqual(infer(data,np.eye(6)),{})

    def test_shared_voice_does_not_resolve_tied_lips(self):
        samples = [(t,{"left":.5,"right":.49}) for t in (.4,1.2,2.)]
        self.assertEqual(director.dialogue_turns.infer(samples,np.ones((3,3))),{})

    def test_never_borrow_unverified_or_manual_material(self):
        row = dict(id="guest0",use="left0",action="replace",
                   candidates=[dict(id=i,score=90) for i in ("left0","right0")])
        for changes in ({"hold":["b"]},{"guard":True},{"exclude":True},{"mute":True},
                        {"foreground_margin":.19},{"event":"relabelled"},{"start":.12},
                        {"sync":dict(method="visual",offset=0,score=92)},
                        {"end":7.93},{"paired":"guest1"},{"people":["guest"]}):
            index={s["id"]:deepcopy(s) for s in self.doc["shots"]}
            index["right0"].update(changes)
            self.assertEqual(list(director._pool(row,index,self.doc["settings"],Counter({"0":1}))),["left"])

    def test_rejects_tampered_ranges_and_candidate_ids(self):
        shots, plan = projects.decisions(self.doc)
        row = next(q for q in plan if q.get("angles"))
        first = row["angles"][0]
        for changes in (dict(start=.2),dict(end=9.),dict(use="guest0")):
            backup = first.copy()
            first.update(changes)
            with patch.object(projects,"decisions",return_value=(shots,plan)), self.assertRaises(ValueError):
                projects.clips_for(self.doc,"main")
            first.update(backup)
