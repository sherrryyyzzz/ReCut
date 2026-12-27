"""Independent audio votes, mouth obstruction and listener cut boundaries."""
import unittest

import numpy as np

from algorithms.optimization.dialogue_memory import recover
from algorithms.optimization.dialogue_pacing import anticipate, bridge
from algorithms.optimization.dialogue_signal import _obstruction
from scripts.score_turns import score


def _conversation(anchors):
    # Nine voiced windows, with little usable lip motion in the middle.
    matrix = np.eye(9, dtype=np.float32)
    samples = []
    for k in range(9):
        who = anchors.get(k)
        if who:
            matrix[k, 4] = matrix[4, k] = .82
        for offset in (.2, .6):
            samples.append((.8*k+offset, {cam: .9 if who == cam else .05 for cam in ("A", "B")}))
    return samples, matrix


class DialogueRecovery(unittest.TestCase):
    def test_separate_same_voice_anchors_recover_obscured_mouth(self):
        local = {0:"A", 2:"A", 6:"B", 8:"A"}
        samples, matrix = _conversation(local)
        self.assertEqual(recover(samples, matrix, local), {**local, 4:"A"})
        self.assertNotIn(4, local)

    def test_missing_audio_similarity_keeps_local_votes(self):
        local = {0:"A", 2:"A", 8:"A"}
        samples, _ = _conversation(local)
        for matrix in (None, np.eye(9)):
            self.assertEqual(recover(samples, matrix, local), local)

    def test_brief_missing_embedding_is_different_from_a_new_voice(self):
        local = {3:"A", 5:"A"}
        samples, matrix = _conversation({})
        matrix[3,5] = matrix[5,3] = .65
        self.assertEqual(recover(samples, matrix, local), local)
        matrix[4,4] = 0.
        self.assertEqual(recover(samples, matrix, local), {**local,4:"A"})
        hidden = [(t,{"B":0.} if int(t/.8)==4 else m) for t,m in samples]
        self.assertEqual(recover(hidden, matrix, local), local)

    def test_near_tie_keeps_uncertain_window_unassigned(self):
        local = {0:"A", 2:"A", 6:"B", 8:"B"}
        samples, matrix = _conversation(local)
        matrix[4, 2] = matrix[2, 4] = .84
        self.assertEqual(recover(samples, matrix, local), local)

    def test_adjacent_audio_does_not_supply_independent_votes(self):
        for local in ({3:"A", 5:"A"}, {0:"A", 1:"A"}):
            with self.subTest(anchors=local):
                samples, matrix = _conversation(local)
                self.assertEqual(recover(samples, matrix, local), local)

    def test_one_camera_cannot_establish_a_competing_mouth(self):
        local = {0:"A", 2:"A", 8:"A"}
        samples, matrix = _conversation(local)
        single = [(t, {"A":motion["A"]}) for t, motion in samples]
        self.assertEqual(recover(single, matrix, local), local)

    def test_remote_votes_cannot_add_an_unavailable_camera(self):
        local = {0:"A", 2:"A", 8:"A"}
        samples, matrix = _conversation(local)
        samples = [(t, {"B":.05} if int(t/.8) == 4 else m) for t,m in samples]
        self.assertEqual(recover(samples, matrix, local), local)


class MouthObstruction(unittest.TestCase):
    def test_horizontal_edge_spanning_both_cheeks(self):
        for value in (30, 220):
            frame = np.full((80, 64), 125, dtype=np.uint8)
            frame[59:] = value
            self.assertTrue(_obstruction(frame))

    def test_short_lip_edge_is_not_an_obstruction(self):
        frame = np.full((80, 64), 125, dtype=np.uint8)
        frame[59:63, 22:42] = 30
        self.assertFalse(_obstruction(frame))


class ListenerTiming(unittest.TestCase):
    def test_response_lead_cannot_cross_a_missing_camera(self):
        cuts = ["A"]*12+["B"]*10
        beats = [(None,{"A","B"},0,.4,{},cam,True,{"B":.6 if i==9 else 0.})
                 for i,cam in enumerate(cuts)]
        self.assertEqual(anticipate(beats,cuts.copy()),["A"]*7+["B"]*15)
        beats[8][1].remove("B")
        self.assertEqual(anticipate(beats,cuts.copy()),cuts)

    def test_returning_voice_keeps_floor_only_if_still_available(self):
        cuts = ["A"]*12+["B"]*10
        speakers = ["A"]*12+["B"]*2+["A"]*2+["B"]*6
        beats = [(None,{"A","B"},0,.4,{},cam,True,{}) for cam in speakers]
        self.assertEqual(bridge(beats,cuts.copy()),["A"]*16+["B"]*6)
        beats[13][1].remove("A")
        self.assertEqual(bridge(beats,cuts.copy()),cuts)

    def test_half_coverage_full_coverage_and_two_sided_padding(self):
        labels = dict(duration=4., camera={"A":"Closeup1", "B":"Closeup2"},
                      spoken={"A":[[0., 4.]], "B":[]},
                      exclusive=[dict(start=0., end=4., agent="A")],
                      gestures=[dict(start=1., end=2., agent="B", form="nod")])
        for start, end, full, padded in ((1., 1.5, False, False), (1., 2., True, False),
                                         (.81, 2.2, True, False), (.8, 2.19, True, False),
                                         (.8, 2.2, True, True)):
            with self.subTest(start=start, end=end):
                timeline = [dict(start=0., end=start, agent="A"),
                            dict(start=start, end=end, agent="B"),
                            dict(start=end, end=4., agent="A")]
                result = score(labels, dict(timeline=timeline, blocked=None))
                self.assertEqual(result["reaction_hits"], 1)
                self.assertEqual(result["full_reactions"], int(full))
                self.assertEqual(result["padded_reactions"], int(padded))
                event, = result["reaction_events"]
                self.assertEqual((event["complete"], event["with_context"]), (full, padded))
