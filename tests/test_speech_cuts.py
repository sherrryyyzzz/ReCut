"""Speech-aware automatic substitutions on synthetic metadata, no source media."""
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from algorithms.optimization import speech_cuts as cuts


def _shot(key, t, light, video, paired=None):
    return dict(id=key, start=float(t), end=t+4., video=video,
                role="alt" if paired else "main", paired=paired,
                event=paired or key, auto_event=paired or key,
                sync=dict(method="audio", score=88, offset=0.),
                view=dict(usable=90, cuts=0), people=[], cut="hard",
                head=[light]*144, tail=[light]*144)


class SpeechCuts(TestCase):
    def setUp(self):
        self.doc = dict(settings=dict(blocked=["person"], mosaic=[], overrides={}))
        self.shots = [_shot("A", 0, 80, "main"),
                      _shot("B", 4, 170, "main"),
                      _shot("C", 8, 170, "main"),
                      _shot("side", 0, 80, "camera", "A"),
                      _shot("far", 4, 170, "another", "B"),
                      _shot("near", 4, 80, "camera", "B")]
        self.plan = [dict(id="A", use="side", action="replace", candidates=[dict(id="side", score=92)]),
                     dict(id="B", use="far", action="replace",
                          candidates=[dict(id="far", score=92), dict(id="near", score=89)]),
                     dict(id="C", use="C", action="keep")]
        self.folder = Path(".")
        self.track = bytes([0]*150+[1]*100+[0]*350)
        self.voice = self.enterContext(patch.object(cuts, "_voice_track", return_value=self.track))
        self.enterContext(patch.object(cuts, "_framing", return_value=(0, None)))

    def refine(self):
        cuts.refine(self.doc, self.shots, self.plan, self.folder)
        return self.plan[1]["use"]

    def test_preserves_clock_and_moves_change_to_quiet_boundary(self):
        original = deepcopy(self.shots)
        before = cuts.measure(self.doc, self.shots, self.plan, self.folder)
        self.assertEqual(self.refine(), "near")
        after = cuts.measure(self.doc, self.shots, self.plan, self.folder)
        self.assertEqual((before["speech_cuts"], after["speech_cuts"]), (1, 0))
        self.assertEqual((before["cuts"], after["cuts"]), (2, 1))
        self.assertEqual(after["events"][0]["t"], 8.)
        self.assertEqual(self.shots, original)
        self.assertEqual([q["use"] for q in self.plan], ["side", "near", "C"])

    def test_vad_requires_both_halves_and_center(self):
        voice = bytes([1]*100)
        self.assertTrue(cuts._speaking(voice, 1.))
        for track in (voice[:50]+bytes(50), bytes(50)+voice[50:],
                      voice[:48]+bytes(4)+voice[52:]):
            self.assertFalse(cuts._speaking(track, 1.))

    def test_missing_audio_or_no_activity_keeps_existing_choice(self):
        for samples in (None, bytes(600)):
            self.voice.return_value = samples
            self.assertEqual(self.refine(), "far")

    def test_masks_manual_edits_and_repeated_events_are_untouched(self):
        for state in (dict(mosaic=["person"]), dict(blocked=["person", "other"]),
                      dict(blocked=[]), dict(overrides={"B": "far"}), dict(edits={"B": {}})):
            saved = deepcopy(self.doc)
            self.doc["settings"].update(state)
            self.assertEqual(self.refine(), "far")
            self.doc = saved
        self.shots[0]["event"] = "B"
        self.assertEqual(self.refine(), "far")
        self.voice.assert_not_called()

    def test_requires_clean_synchronous_candidate(self):
        valid = deepcopy(self.shots[-1])
        for change in (dict(people=["person"]), dict(hold=["track"]), dict(exclude=True),
                       dict(guard=True), dict(event="A"), dict(auto_event="manual"),
                       dict(paired="A"), dict(start=4.5, end=8.5), dict(end=8.20),
                       dict(sync={"method": "audio", "score": 82}),
                       dict(sync={"method": "audio", "score": 82, "offset": None}),
                       dict(sync={"method": "visual", "score": 97, "offset": 0.})):
            with self.subTest(change=change):
                self.shots[-1] = {**valid, **change}
                self.assertEqual(self.refine(), "far")
        self.shots[-1] = valid
        self.plan[1]["candidates"][1].update(mosaic=True)
        self.assertEqual(self.refine(), "far")

    def test_speech_cannot_force_inferior_angle_or_add_candidate(self):
        self.plan[1]["candidates"][1]["score"] = 60
        self.assertEqual(self.refine(), "far")
        self.plan[1]["candidates"].pop()
        self.assertEqual(self.refine(), "far")

    def test_continuity_does_not_promote_partially_out_of_frame_closeup(self):
        self.shots[-1].update(reaction=dict(coverage=.4, body=.1))
        self.assertEqual(self.refine(), "far")

    def test_keeps_presence_warning_on_changed_angle(self):
        self.shots[1].update(guard=True)
        self.plan[1]["reason"] = "远景身份不确定，避开该画面。比较 2 路同期画面。"
        self.assertEqual(self.refine(), "near")
        self.assertTrue(self.plan[1]["reason"].startswith("远景身份不确定，避开该画面。"))

    def test_gap_blocks_continuation_and_counting(self):
        self.plan[1].update(action="skip", use=None)
        self.assertIsNone(self.refine())
        metric = cuts.measure(self.doc, self.shots, self.plan, self.folder)
        self.assertEqual(metric["gaps"], [[4., 8.]])
        self.assertEqual((metric["longest"], metric["cuts"]), (4., 0))

    def test_matching_views_can_span_files_but_not_different_crops(self):
        a, b = self.shots[0], self.shots[3]
        image = np.random.default_rng(33).integers(0, 256, (96, 128, 3), dtype=np.uint8)
        view = cuts._tiles(image)
        f = {"A": (0., view), "side": (0., view)}
        self.assertTrue(cuts._continuous(a, b, f))
        f["side"] = (.20, view)
        self.assertFalse(cuts._continuous(a, b, f))

    def test_lip_tiebreak_is_limited_to_single_closeup_and_voiced_interval(self):
        shot = self.shots[-1]
        shot.update(reaction=dict(coverage=.98, clipped=0., mouth=.4))
        shot["view"]["simultaneous"] = 1
        self.assertEqual(cuts._talker(shot, bytes(600), 4.), 0.)
        voiced = bytes([1]*600)
        self.assertGreater(cuts._talker(shot, voiced, 4.), 0.)
        shot["view"]["simultaneous"] = 2
        self.assertEqual(cuts._talker(shot, voiced, 4.), 0.)


class AdvanceSpeechCut(TestCase):
    """Only the end of a proven clean and synchronous previous take may be borrowed."""

    def setUp(self):
        self.doc = dict(settings=dict(blocked=["person"], mosaic=[], overrides={}, edits={}))
        self.shots = [_shot("A", 0, 60, "main"),
                      _shot("B", 4, 110, "main"),
                      _shot("lead", 0, 170, "camera", "A"),
                      _shot("selected", 4, 170, "camera", "B")]
        self.shots[1]["people"] = ["person"]
        for s in self.shots:
            s["view"].update(simultaneous=1, face=98)
            s["reaction"] = dict(coverage=1., clipped=0., body=1., mouth=.26)
        self.plan = [dict(id="A", use="A", action="keep", candidates=[], reason="keep"),
                     dict(id="B", use="selected", action="replace", reason="automatic",
                          candidates=[dict(id="selected", score=92)])]
        # One 320 ms pause around 3.6 s. Speech continues through the 4 s join.
        self.track = bytes([1]*172 + [0]*16 + [1]*212)
        self.voice = self.enterContext(patch.object(cuts, "_voice_track", return_value=self.track))
        self.folder = Path(".")

    def advance(self):
        plan = deepcopy(self.plan)
        cuts.advance(self.doc, self.shots, plan, self.folder)
        return plan

    def test_moves_picture_to_pause_without_mutating_source_timing_or_selection(self):
        original = deepcopy(self.shots)
        before = cuts.measure(self.doc, self.shots, self.plan, self.folder)
        result = self.advance()
        self.assertEqual(self.shots, original)
        self.assertEqual([q["use"] for q in result], ["A", "selected"])
        self.assertNotIn("lead_in", result[0])
        self.assertAlmostEqual(result[1]["lead_in"], .4)
        self.assertEqual(result[1]["lead_shot"], "lead")
        after = cuts.measure(self.doc, self.shots, result, self.folder)
        self.assertEqual((before["speech_cuts"], after["speech_cuts"]), (1, 0))
        self.assertEqual(len(after["events"]), 1)
        self.assertAlmostEqual(after["events"][0]["t"], 3.6)
        self.assertAlmostEqual(after["longest"], 4.4)
        from algorithms.optimization.continuity import analyze_continuity
        report = analyze_continuity(self.shots,result)
        self.assertAlmostEqual(report["cuts"][0]["time"],3.6)
        self.assertAlmostEqual(report["duration_after"],8.)
        self.assertFalse(report["duration_changes"])

    def test_consistent_nonzero_camera_offset_uses_the_main_audio_clock_once(self):
        for alt in self.shots[2:]:
            alt["start"] += 1.6
            alt["end"] += 1.6
            alt["sync"]["offset"] = 1.6
        self.plan = self.advance()
        self.assertAlmostEqual(self.plan[1]["lead_in"], .4)
        self.assertEqual(self.advance(), self.plan)

    def test_requires_adjacent_keep_and_replace_without_gaps(self):
        original = self.plan[0]
        for changes in (dict(action="skip", use=None), dict(action="replace", use="lead")):
            with self.subTest(changes=changes):
                self.plan[0] = {**original, **changes}
                self.assertEqual(self.advance(), self.plan)
        self.plan[0] = original
        self.shots[0]["end"] -= .5
        self.shots[2]["end"] -= .5
        self.assertEqual(self.advance(), self.plan)

    def test_requires_clear_and_safe_adjacent_views(self):
        for i in (2, 3):
            original = self.shots[i]
            for changes in (dict(people=["person"]), dict(hold=["track"]), dict(guard=True),
                            dict(exclude=True), dict(mute=True), dict(foreground_margin=.2),
                            dict(distant_group=True), dict(auto_event="manual"),
                            dict(reaction={**original["reaction"], "coverage": .2}),
                            dict(view={**original["view"], "cuts": 1}),
                            dict(view={**original["view"], "simultaneous": 2})):
                with self.subTest(shot=original["id"], changes=changes):
                    self.shots[i] = {**original, **changes}
                    self.assertEqual(self.advance(), self.plan)
            self.shots[i] = original

    def test_requires_audio_and_a_contiguous_take_from_the_selected_camera(self):
        original = self.shots[2]
        for changes in (dict(video="other"), dict(paired="B"), dict(start=.5, end=4.5),
                        dict(sync={**original["sync"], "method": "visual"}),
                        dict(sync={**original["sync"], "score": 40}),
                        dict(sync={**original["sync"], "offset": -.5})):
            with self.subTest(changes=changes):
                self.shots[2] = {**original, **changes}
                self.assertEqual(self.advance(), self.plan)
        self.shots[2] = original
        self.shots[3]["sync"]["offset"] = .5
        self.assertEqual(self.advance(), self.plan)

    def test_no_lead_in_over_manual_choices_masks_or_crops(self):
        default = self.doc["settings"]
        for changes in (dict(overrides={"B": "selected"}), dict(mosaic=["person"]),
                        dict(edits={"A": {"people": []}}), dict(edits={"lead": {"people": []}})):
            with self.subTest(changes=changes):
                self.doc["settings"] = {**default, **changes}
                self.assertEqual(self.advance(), self.plan)
        self.doc["settings"] = default
        for row in self.plan:
            with self.subTest(crop=row["id"]):
                row["crop"] = dict(size=.9)
                self.assertEqual(self.advance(), self.plan)
                del row["crop"]

    def test_never_moves_an_already_quiet_cut_or_guesses_a_pause(self):
        for track in (None, bytes(400), bytes([1]*400), bytes([1]*150 + [0]*250)):
            self.voice.return_value = track
            self.assertEqual(self.advance(), self.plan)
