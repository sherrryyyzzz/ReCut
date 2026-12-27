"""A normally quiet mouth can corroborate short, acoustically distinct replies."""
import unittest

import numpy as np

from algorithms.optimization import dialogue_replies


def _meeting():
    # A speaker outside the picture dominates the room. A listener smiles a
    # lot and receives two erroneous local votes. Another listener replies.
    cues = [{"":.69, "smile":.39, "quiet":.01, "other":.03} for _ in range(40)]
    affinity = np.eye(len(cues))
    votes = {i:"" for i in range(len(cues))}
    for i,peak in ((4,.85), (13,.18), (23,.38)):
        for j in (i,i+1):
            cues[j].update({"":.03, "smile":.78})
            votes.pop(j)
        affinity[i,i+1] = affinity[i+1,i] = .60
        cues[i+1]["quiet"] = peak
    votes.update({13:"smile", 14:"smile"})
    affinity[13,23] = affinity[23,13] = .41
    return cues, affinity, votes


def _resolve(cues, affinity, votes):
    samples = [(.8*i+dt, dict(frame))
               for i,frame in enumerate(cues) for dt in (.2,.6)]
    confirmed = {}
    result = dialogue_replies.resolve(samples, affinity, votes, confirmed)
    return result, confirmed


class IndependentReplies(unittest.TestCase):
    def test_local_support_and_directly_corroborated_replies(self):
        cues, affinity, votes = _meeting()
        original = votes.copy()
        labels, confirmed = _resolve(cues, affinity, votes)
        self.assertEqual(confirmed, dict.fromkeys([4,5,13,14,23,24],"quiet"))
        self.assertEqual(labels, {**original, **confirmed})
        self.assertEqual(votes, original)

    def test_unrelated_weak_bursts_never_transfer(self):
        cues, affinity, votes = _meeting()
        affinity[13,23] = affinity[23,13] = .14
        labels, confirmed = _resolve(cues, affinity, votes)
        self.assertEqual(confirmed, {4:"quiet", 5:"quiet"})
        self.assertEqual(labels[13],"smile")

    def test_not_a_voice_break_or_existing_speaker(self):
        cues, affinity, votes = _meeting()
        affinity[3,4] = affinity[4,3] = .72
        votes[13] = ""
        labels, confirmed = _resolve(cues, affinity, votes)
        self.assertFalse(confirmed)
        self.assertEqual(labels, votes)

    def test_ambiguous_or_missing_support(self):
        cues, affinity, votes = _meeting()
        cues[5]["other"] = .65
        cues[13].pop("quiet")
        self.assertFalse(_resolve(cues, affinity, votes)[1])

    def test_silence_and_popular_voice_are_not_new_utterances(self):
        cues, affinity, votes = _meeting()
        affinity[4,:] = affinity[:,4] = 0.
        affinity[13:15,32] = affinity[32,13:15] = .66
        self.assertFalse(_resolve(cues, affinity, votes)[1])

    def test_do_not_trigger_in_balanced_discussion(self):
        cues, affinity, votes = _meeting()
        for k in range(0,40,2):
            if k in votes:
                votes[k]="other"
        self.assertFalse(_resolve(cues, affinity, votes)[1])
