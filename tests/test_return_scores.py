"""Synthetic source frames and annotations for the return benchmark."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts import check_return_masks as scores


def _shot(start, end, paths, action="mosaic", absent=None):
    return dict(id=str(start), use=str(start), action=action, m=paths, absent=absent,
                start=round(start / scores.FPS, 6), end=round(end / scores.FPS, 6))


class ReturnScores(unittest.TestCase):
    def test_first_frame_and_return_probe_are_independent_of_extra_samples(self):
        head = [0, 0, 10, 10]
        labels = {str(n): dict(a=head if n in (0, 2520, 2857, 2862) else None, b=[])
                  for n in (*scores.INITIAL, *scores.EXTRA)}
        full = [[[0, 0, 0, 1, 1]]]
        plan = [_shot(0, scores.RETURN, full, "keep"),
                _shot(scores.RETURN, 2853, full),
                _shot(2853, scores.COUNT, [[[0, 0, 0, .5, .5]]])]
        with patch.multiple(scores, WIDTH=64, HEIGHT=32, RETURN_HEAD=head):
            result = scores.score(plan, labels, events=True)
        first = result["events"][0]
        self.assertEqual((first["frame"], first["target"]), (0, 0))
        self.assertEqual(result["absent"]["clear_frames"], 1212)
        self.assertEqual(result["initial"]["target"], 3)
        self.assertEqual(result["extra"]["target"], 1)
        self.assertEqual(result["initial"]["local_hit"], 1)
        self.assertTrue(result["reentry"]["probe_full"])
        self.assertEqual(result["reentry"]["first_local_hit"]["frame"], 2862)

    def test_overlapping_paths_and_independent_half_open_pauses(self):
        paths = [[[0, 0, 0, .625, 1]], [[0, .375, 0, .625, 1]]]
        pauses = [[[0, .066667]], [[.033333, .1]]]
        plan = [_shot(0, 4, paths, "keep"), _shot(4, 9, paths, absent=pauses)]
        with patch.multiple(scores, WIDTH=64, HEIGHT=32, COUNT=9):
            areas = [mask.mean() for _, _, mask in scores._frames(plan)]
        self.assertEqual(areas, [0, 0, 0, 0, .625, 0, .625, 1, 1])

    def test_face_thresholds_and_bystander_indices(self):
        mask = np.zeros((10, 100), bool)
        mask[:, :10] = True
        faces = [[0, 0, 20, 10], [0, 0, 100, 10], [1, 0, 100, 10]]
        for left, miss, severe in [(1, False, False), (5, True, False), (6, True, True)]:
            sample = dict(a=[left, 0, left+10, 10], b=faces)
            row = scores._observation(0, "0", mask, .1, False, "initial", sample)
            self.assertEqual((row["miss"], row["under_half"]), (miss, severe))
            self.assertEqual((row["spill"], row["light"]), ([0], [1]))
