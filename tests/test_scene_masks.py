"""Synthetic geometry only. Never load any of the scene annotations or plans."""
import copy
import json
import unittest

from scripts import check_scene_masks as scores


def _shot(start, end, paths, *, action="mosaic", absent=None):
    return dict(id=str(start), use=str(start), action=action, m=paths, absent=absent,
                start=round(start / scores.FPS, 6), end=round(end / scores.FPS, 6))


def _labels():
    return {str(n): dict(a=None, b=[]) for n in scores.SAMPLES}


class SceneMasks(unittest.TestCase):
    def test_thresholds_and_wrong_count_per_time_not_per_face(self):
        plan = [_shot(0, 600, [[[0, 0, 0, .5, 1]]])]
        labels = _labels()
        labels["6"] = dict(a=[631, 0, 641, 10], b=[[639, 0, 649, 10], [639, 0, 650, 10]])
        labels["18"] = dict(a=[632, 0, 642, 10], b=[[635, 0, 645, 10], [0, 0, 10, 10]])
        labels["30"] = dict(a=None, b=[[0, 0, 10, 10]])
        labels["594"] = dict(a=[1000, 0, 1010, 10], b=[])
        source = copy.deepcopy((plan, labels))
        result = scores.score(plan, labels)
        self.assertEqual(source, (plan, labels))
        events = result.pop("events")
        self.assertEqual(result, dict(miss=2, visible=3, spill=3, others=5, local=1,
                                      full=0, full_frames=0, light=1, wrong=1, area=.5))
        self.assertEqual([r["frame"] for r in events], list(range(6, 600, 12)))
        self.assertEqual(events[1], dict(frame=18, seconds=.6, target=.8, others=[.5, 1.],
                                         full=False, miss=True, spill=2))
        self.assertIsNone(events[2]["target"])
        self.assertFalse(events[2]["miss"])
        self.assertEqual(result, scores.score(plan, labels, events=False))
        json.dumps(events, allow_nan=False)

    def test_overlap_and_full_screen_are_scored_on_all_600_frames(self):
        # Two overlapping masks cover exactly 95% of the frame together.
        paths = [[[0, 0, 0, .625, 1]], [[0, .375, 0, .575, 1]]]
        plan = [_shot(0, 30, paths), _shot(30, 600, paths, action="keep")]
        labels = _labels()
        for n in ("6", "30"):
            labels[n] = dict(a=[500, 0, 900, 10], b=[[1152, 0, 1280, 10]])
        result = scores.score(plan, labels)
        self.assertEqual((result["full_frames"], result["full"], result["area"]), (30, 1., .0475))
        self.assertEqual((result["visible"], result["local"], result["miss"]), (2, 0, 1))
        self.assertEqual(result["events"][0]["target"], 1.)
        self.assertEqual(result["events"][0]["others"], [.5])
        self.assertTrue(result["events"][0]["full"])
        self.assertFalse(result["events"][2]["full"])

    def test_shot_relative_interpolation_and_independent_half_open_absences(self):
        moving = [[0, 0, 0, .125, 1], [.8, .5, 0, .125, 1]]
        static = [[0, .75, 0, .25, 1]]
        plan = [_shot(0, 6, [], action="keep"),
                _shot(6, 600, [moving, static], absent=[[[0, .4]], [[.4, .8]]])]
        labels = _labels()
        for n in ("6", "18", "30"):
            labels[n] = dict(a=[320, 0, 480, 10], b=[[1000, 0, 1200, 10]])
        rows = scores.score(plan, labels)["events"]
        self.assertEqual([(r["target"], r["others"]) for r in rows[:3]],
                         [(0., [1.]), (1., [0.]), (0., [1.])])

    def test_diagonal_mask_overlap_and_clipping(self):
        masks = [(-4, -8, 6, 6), (3, 3, 10, 10), (3, 3, 5, 4)]
        self.assertEqual(scores._coverage([0, 0, 10, 10], masks), .76)
        with self.assertRaises(ValueError):
            scores._coverage([0, 0, 1281, 10], masks)

    def test_missing_samples_or_unexpected_edits_fail(self):
        labels = _labels()
        with self.assertRaises(ValueError):
            scores.score([_shot(0, 600, [])], {**labels, "0": labels["6"]})
        for plan in ([_shot(0, 599, [])], [_shot(0, 4, []), _shot(5, 600, [])],
                     [dict(_shot(0, 600, []), use="other")],
                     [_shot(0, 600, [[[0, 0, 0, 1, 1]]], absent=[[], []])]):
            with self.assertRaises(ValueError):
                scores.score(plan, labels)
