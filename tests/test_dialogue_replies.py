"""Synthetic dialogue only. Speaker labels and approved pictures are independent."""
from copy import deepcopy
import unittest

import numpy as np

from algorithms.optimization import dialogue, dialogue_replies as replies


def _reply():
    # Sixteen voiced windows. B speaks rarely, with lip motion on the approach
    # and release but an obscured mouth during the two well-connected windows.
    lips = [dict(A=.8, B=.01, C=.01) for _ in range(16)]
    lips[4].update(A=.03, B=.34)
    lips[5].update(A=.03)
    lips[6].update(A=.04)
    lips[7].update(B=.12)
    affinity = np.eye(len(lips))
    affinity[5,6] = affinity[6,5] = .78
    votes = {i:"A" for i in range(len(lips)) if i not in (4,5,6)}
    votes[4] = "B"
    return lips, affinity, votes


def _samples(lips):
    return [(.8*i+offset, dict(row)) for i,row in enumerate(lips) for offset in (.2,.6)]


def _beats(turns, allowed=None):
    rows = []
    for i,speaker in enumerate(turns):
        pool = {cam:(cam,90) for cam in (allowed or {}).get(i,"ABC")}
        values = {cam:2.2 if cam == speaker else 0. for cam in pool}
        rows.append(({}, pool, i*.4, (i+1)*.4, values, speaker, 1., {}))
    return rows


class ShortVoiceEvidence(unittest.TestCase):
    def test_unique_rare_voice_and_bilateral_lips_work_without_prior_vote(self):
        lips, matrix, votes = _reply()
        for prior in (votes, {k:v for k,v in votes.items() if k != 4}):
            original = prior.copy()
            got = replies.resolve(_samples(lips), matrix, prior)
            self.assertEqual(got, {**original, 5:"B", 6:"B"})
            self.assertEqual(prior, original)

    def test_one_sided_lip_motion_requires_a_nearby_agreeing_vote(self):
        lips, matrix, votes = _reply()
        lips[7]["B"] = .01
        self.assertEqual(replies.resolve(_samples(lips), matrix, votes)[5], "B")
        votes[4] = "C"
        self.assertEqual(replies.resolve(_samples(lips), matrix, votes), votes)

    def test_different_rare_speakers_supported_by_opposite_edges_abstain(self):
        lips, matrix, votes = _reply()
        votes[7] = "C"
        lips[7].update(A=.01, C=.44)
        self.assertEqual(replies.resolve(_samples(lips), matrix, votes), votes)

    def test_clear_lips_in_either_core_window_preserve_local_speaker(self):
        for k in (5,6):
            with self.subTest(window=k):
                lips, matrix, votes = _reply()
                votes[k] = "A"
                lips[k]["A"] = .82
                self.assertEqual(replies.resolve(_samples(lips), matrix, votes), votes)

    def test_voice_novelty_and_frequency_both_matter(self):
        lips, matrix, votes = _reply()
        frequent = {**votes, 0:"B", 1:"B", 2:"B"}
        self.assertEqual(replies.resolve(_samples(lips), matrix, frequent), frequent)
        matrix[5:7,13] = matrix[13,5:7] = .61
        self.assertEqual(replies.resolve(_samples(lips), matrix, votes), votes)

    def test_insufficient_evidence_cannot_supply_a_reply(self):
        lips, matrix, votes = _reply()
        samples = _samples(lips)
        sparse = matrix.copy()
        sparse[10:,10:] = 0.
        partial = deepcopy(samples)
        partial[11][1].pop("B")
        for rows, sim in ((samples,None), (samples,np.eye(16)), (samples,sparse),
                          (samples[:22],matrix), (partial,matrix)):
            self.assertEqual(replies.resolve(rows, sim, votes), votes)

    def test_remote_voice_label_never_authorizes_the_missing_view(self):
        lips, matrix, votes = _reply()
        lips[13].pop("B")
        votes.pop(13)
        matrix[5:7,13] = matrix[13,5:7] = .49
        got = replies.resolve(_samples(lips), matrix, votes)
        self.assertEqual(got[13], "B")
        rows = _beats([got[i//2] for i in range(32)], {26:"AC", 27:"AC"})
        picture = dialogue._choose(replies.exchanges(rows))
        for i in (26,27):
            self.assertEqual(rows[i][5], "B")
            self.assertNotIn("B", rows[i][4])
            self.assertIn(picture[i], "AC")
        matrix[13,0] = matrix[0,13] = .72
        self.assertNotIn(13, replies.resolve(_samples(lips), matrix, votes))


class ShortReplyPictures(unittest.TestCase):
    def test_real_chooser_follows_both_successive_replies_without_flash_cuts(self):
        turns = "A"*8+"B"*4+"C"*5+"A"*9
        rows = _beats(turns)
        before = dialogue._choose(rows)
        after = dialogue._choose(replies.exchanges(rows))
        self.assertNotIn("B", before[8:12])
        self.assertEqual(after[8:17], list(turns[8:17]))
        edges = dialogue.dialogue_pacing._boundaries(after)
        self.assertTrue(all(b-a >= 5 for a,b in zip(edges, edges[1:])))

    def test_excluded_camera_never_gets_a_score_even_during_an_exchange(self):
        turns = "A"*8+"B"*4+"C"*5+"A"*9
        rows = _beats(turns, {i:"AC" for i in range(len(turns))})
        prior = deepcopy(rows)
        chosen = dialogue._choose(replies.exchanges(rows))
        self.assertNotIn("B", chosen)
        for i,row in enumerate(rows):
            self.assertEqual(set(row[4]), set(row[1]))
            if turns[i] == "B":
                self.assertEqual(row, prior[i])
        self.assertGreater(rows[12][4]["C"], prior[12][4]["C"])

    def test_isolated_reply_and_distant_exchange_get_no_boost(self):
        rows = _beats(["A"]*9 + ["B"]*4 + [None]*6 + ["C"]*5 + ["A"]*8)
        expected = deepcopy(rows)
        self.assertEqual(replies.exchanges(rows), expected)
