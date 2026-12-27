"""The evaluation operates on annotation intervals, never on inferred scores."""
from copy import deepcopy
import unittest

from scripts.judge_dialogue import judge


def row(a, b, p, **extra):
    return dict(start=a, end=b, agent=p, **extra)


class DialogueEvaluation(unittest.TestCase):
    def setUp(self):
        self.labels = dict(
            duration=12., camera=dict(A="Closeup2", B="Closeup4", C="Closeup3"),
            spoken=dict(A=[[0., 5.]], B=[[4., 8.]], C=[[9., 11.]]),
            focus=[row(1, 3, "B", looks_at="A"), row(4, 8, "B", looks_at="A"),
                   row(9, 10, "B", looks_at="A")],
            focus_known=[row(1, 8, "B"), row(9, 10, "B")],
            head_known=[row(0., 10., "B")], offscreen=[row(7, 8, "B")],
            gestures=[row(1, 1.4, "B", form="nod"), row(2, 2.4, "B", form="shake"),
                      row(3.4, 4.1, "B", form="nod"), row(4., 4.5, "A", form="nod"),
                      row(5.5, 6.2, "B", form="nod"), row(8.1, 8.4, "B", form="nod")])

    def test_solo_nonblocked_on_camera_and_independent_full_count(self):
        r = judge(self.labels, [row(0, 4, "Closeup2"), row(4, 12, "B")], "C")
        self.assertEqual(r["eligible_s"], 6.)
        self.assertEqual(r["matched_s"], 6.)
        self.assertEqual(r["matched_pct"], 100.)
        self.assertEqual(r["all_solo_s"], 7.)
        self.assertEqual(r["all_solo_pct"], 85.71)
        self.assertEqual(r["blocked_solo_s"], 2.)
        self.assertEqual(r["overlap_s"], 1.)
        self.assertEqual(r["no_word_s"], 2.)
        self.assertEqual(r["shown_off_camera_s"], 1.)

    def test_attention_during_only_anothers_solo_and_known_denominator(self):
        out = judge(self.labels, [row(0, 12, "B")], "A")
        self.assertEqual(out["listener_s"], 6.)
        self.assertEqual(out["gaze_known_s"], 4.)
        self.assertEqual(out["gazing_at_speaker_s"], 2.)
        self.assertEqual(out["gazing_pct"], 50.)
        self.assertEqual(out["gaze_missing_s"], 2.)
        self.assertEqual(out["head_missing_s"], 1.)
        self.assertEqual(out["when_blocked_speaks"]["listener_s"], 4.)
        self.assertEqual(out["when_blocked_speaks"]["gazing_pct"], 66.67)

    def test_nod_cannot_overlap_owners_speech_or_be_in_a_pause(self):
        for portion, hits in [(1.19, 0), (1.20, 1), (12., 1)]:
            r = judge(self.labels, [row(0, portion, "B")])
            self.assertEqual((r["nod_total"], r["nod_hits"]), (1, hits))
        self.assertEqual(judge(self.labels, [row(0, 12, "B")], "B")["nod_total"], 0)

    def test_no_labels_is_unknown_not_zero_attention(self):
        unknown = deepcopy(self.labels)
        for field in ("focus", "focus_known", "head_known", "gestures"):
            del unknown[field]
        r = judge(unknown, [row(0, 12, "B")])
        self.assertIsNone(r["gazing_pct"])
        self.assertIsNone(r["gazing_at_speaker_s"])
        self.assertEqual(r["gaze_missing_s"], 6.)
        self.assertEqual(r["head_missing_s"], 6.)

    def test_listener_actions_spanning_pause_and_own_speech_are_distinct(self):
        labels = dict(self.labels, gestures=[row(1, 2., "B", form="smile"), row(8, 9, "B", form="turn"),
                                            row(4, 5, "B", form="smile"), row(1, 2, "A", form="nod")])
        out = judge(labels, [row(0, 1.5, "B"), row(8, 8.4, "B")])
        self.assertEqual((out["reaction_total"], out["reaction_hits"]), (2, 1))
        self.assertEqual(out["nod_total"], 0)
        self.assertEqual(judge(dict(labels, unknown=[[1., 2.]]), [])["reaction_total"], 1)
        self.assertEqual(judge(labels, [], "B")["reaction_total"], 0)

    def test_source_gaps_and_group_shots_never_shift_or_claim_a_participant(self):
        rows = [row(0, 3, "A"), row(3, 5, "Closeup2"), row(5, 6, None), row(9, 11, "C")]
        r = judge(self.labels, rows)
        self.assertEqual(r["longest_s"], 5.)
        self.assertEqual(r["runs"], 2)
        self.assertEqual(r["non_closeup_s"], 1.)
        self.assertEqual(r["cut_gap_s"], 4.)
        self.assertEqual(r["matched_s"], 6.)

    def test_empty_and_invalid_sources(self):
        silent = dict(self.labels, spoken=dict(A=[], B=[], C=[]))
        r = judge(silent, [])
        self.assertIsNone(r["matched_pct"])
        self.assertEqual(r["no_word_s"], 12.)
        for bad in ([row(0, 2, "D")], [row(0, 5, "A"), row(4, 6, "B")], [row(5, 13, "C")]):
            with self.assertRaises(ValueError):
                judge(self.labels, bad)
