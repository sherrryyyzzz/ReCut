"""Guards for no-mask editing must cover the chosen picture, including alternatives."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from algorithms.optimization import avoidance, foreground, speech_cuts
from backend import projects


def meeting():
    doc = projects.make("no-mask", "No mask")
    doc["settings"].update(blocked=["a"])
    doc["people"] = [{"id": p} for p in ("a", "b")]
    doc["videos"] = [dict(id=p, source=p+".mp4") for p in ("main", "alt")]
    doc["shots"] = [
        dict(id=k, video=v, role=v, start=t, end=t+4, people=["b"], exclude=False,
             event=e, auto_event=e, view=dict(simultaneous=1, cuts=0, usable=90, face=80),
             **(dict(paired=e, sync=dict(method="audio", offset=0., score=80),
                     reaction=dict(coverage=1.)) if v=="alt" else {}))
        for k, v, t, e in [("first","main",0,"first"), ("second","main",4,"second"),
                            ("prev","alt",0,"first"), ("next","alt",4,"second")]]
    doc["shots"][1]["people"] = ["a"]
    return doc


class Avoidance(TestCase):
    def test_shared_observation_is_a_warning_on_both_roles(self):
        for i in (0, 3):
            doc = meeting()
            doc["shots"][i]["return_masks"] = {"a":[{"path":[[0., .2, .3, .1, .2]]}]}
            original = deepcopy(doc)
            shots, plan = projects.decisions(doc)
            self.assertEqual("presence", shots[i]["guard_reason"])
            self.assertEqual(plan[i != 0]["action"], "replace" if i==0 else "skip")
            self.assertEqual(doc, original)

    def test_cleared_owner_is_respected_and_away_never_releases_risk(self):
        doc = meeting()
        shot = doc["shots"][0]
        shot["return_masks"] = {"a":[{"path":[[0., .1, .2, .2, .3]]}]}
        doc["settings"]["edits"]["first"] = {"cleared":["a"]}
        self.assertEqual(projects.decisions(doc)[1][0]["action"], "keep")
        doc["settings"]["edits"] = {}
        shot.update(return_masks={"a":[{"away":True}]}, return_risks=["a"])
        self.assertEqual(projects.decisions(doc)[1][0]["action"], "replace")

    def test_repeated_distinct_colour_required_and_only_at_bottom_corner(self):
        blue = np.array([.22, -.05, -.17])
        self.assertIsNone(avoidance._reference([blue]))
        self.assertIsNone(avoidance._reference([blue, -blue]))
        self.assertIsNone(avoidance._reference([blue*.3, blue*.4]))
        ref = avoidance._reference([blue, blue*.96, blue*.98])
        image = np.zeros((90,120,3))
        image[20:90,:30] = blue
        self.assertFalse(avoidance._foreground(image, ref))
        image[:65] = 0
        self.assertTrue(avoidance._foreground(image, ref))
        self.assertFalse(avoidance._foreground(np.roll(image, 40, axis=1), ref))

    def test_corner_width_and_face_safety(self):
        bg = np.full((144, 192), 180, np.uint8)
        picture = bg.copy()
        picture[123:, :42] = 30
        self.assertGreater(foreground._intrusion(picture, bg), .14)
        picture[123:, :75] = 30
        self.assertEqual(foreground._intrusion(picture, bg), 0.)
        self.assertFalse(foreground._safe({"tracks":{"b":[[0, .05, .3, .1, .2]]}}, .78))

    def test_earlier_cut_preserves_main_audio_and_never_borrows_blocked_tail(self):
        doc = meeting()
        for s, light in zip(doc["shots"], (60,110,170,170)):
            s.update(head=[light]*144, tail=[light]*144)
        voice = bytes([1]*172+[0]*16+[1]*212)
        with patch.object(speech_cuts, "_voice_track", return_value=voice):
            clips = projects.clips_for(doc, "main")
            self.assertEqual([(c["start"], c["end"]) for c in clips], [(0,3.6), (3.6,8)])
            self.assertEqual([(c["audio"]["start"], c["audio"]["end"]) for c in clips], [(0,3.6), (3.6,8)])
            self.assertEqual(sum(c["duration"] for c in clips), 8.)
            self.assertEqual(clips[0]["audio"]["source"], clips[1]["audio"]["source"])
            self.assertNotEqual(clips[1]["audio"]["source"], clips[1]["source"])
            doc["shots"][2]["people"] = ["a"]
            self.assertEqual(projects.clips_for(doc, "main")[1]["start"], 4.)
