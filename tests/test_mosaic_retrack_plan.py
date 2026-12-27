"""Shot-local reselection must not rewrite the already edited part of a clip."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from algorithms.optimization import mosaic
from backend import projects


def at(path, t):
    """Sample coordinates independently, including held endpoints."""
    times, *columns = zip(*path)
    return [np.interp(t, times, axis) for axis in columns]


def segment(start, box=(.32, .24, .46, .3), **changes):
    return {"start": start, "path": [[start, *box]], **changes}


class TestSuffix(unittest.TestCase):
    def test_switch_has_no_ramp_and_no_duplicate_ticks(self):
        base = [[.2, .1, .1, .3, .4], [.6, .3, .4, .2, .3]]
        before = deepcopy(base)
        for start in (.000001, .1, .2, .200001, .333333, .6, .600001, .9):
            with self.subTest(start=start):
                new = [[start, .7, .4, .1, .1]]
                result = mosaic._replace_suffix(base, new)
                last = round(start-.000001, 6)
                self.assertEqual(result[-2][0], last)
                self.assertEqual(result[-1], new[0])
                self.assertTrue(all(a[0] < b[0] for a,b in zip(result, result[1:])))
                for t in np.linspace(0, last, 21):
                    np.testing.assert_allclose(at(result, t), at(base, t), atol=1e-6)
        self.assertEqual(base, before)
        new = [[0., .5, .6, .2, .2]]
        self.assertEqual(mosaic._replace_suffix(base, new), new)


class TestReselectionPlan(unittest.TestCase):
    def setUp(self):
        doc = self.doc = projects.make("fixture", "人物交替")
        doc["people"] = [dict(id=p, name=p) for p in ("a", "b")]
        doc["videos"] = [dict(id="v", role="main", source="main.mp4")]
        self.shot = dict(id="s", role="main", video="v", start=3., end=5., exclude=False,
                         people=["b", "a"], event="", tracking={"frames":60}, incomplete={},
                         tracks={"a":[[i/5, .17+i*.01, .3, .1, .17] for i in range(10)],
                                 "b":[[i/5, .63, .4, .18, .2] for i in range(10)]})
        doc["shots"] = [self.shot, dict(deepcopy(self.shot), id="second", start=5., end=7.)]
        self.spec = {}
        doc["settings"].update(blocked=["a","b"], mosaic=["a","b"], mosaic_styles={"a":self.spec})
        self.base = self.plan()[0]
        self.key = self.base["mosaic_keys"][0]

    def plan(self):
        return projects.public(self.doc)["plan"]

    def select(self, *segments):
        self.spec["retracks"] = {"s": {self.key:list(segments)}}

    def test_suffix_preserves_original_size_motion_and_future_offset_anchors(self):
        # The second offset lies after the reselection but still determines
        # how the original correction moves in the first half of the shot.
        points = [[.2, -.03, 0.], [1.7, .12, .06]]
        self.spec.update(style="coarse", size=150, sizes={"s":125}, offsets={"s":{self.key:points}})
        prior, other_shot = self.plan()
        original, untouched = prior["mosaic"]
        start = .915
        tail = [[start, .1, .2, .55, .35], [1.6, .18, .11, .45, .4]]
        self.select(segment(start, path=tail))
        before = deepcopy(self.doc)
        c, second = self.plan()
        self.assertEqual(second, other_shot)
        self.assertTrue(c["mosaic_retracked"] and c["mosaic_review"])
        self.assertEqual(c["mosaic_owners"], ["a", "b"])
        self.assertEqual(c["mosaic_keys"], prior["mosaic_keys"])
        self.assertEqual(c["mosaic"][1], untouched)
        changed = c["mosaic"][0]
        for t in np.linspace(0, .914999, 90):
            np.testing.assert_allclose(at(changed, t), at(original, t), atol=1e-6)
        self.assertEqual(changed[-2:], tail)
        widths = [max(row[3] for row in path) for path in prior["mosaic"]]
        np.testing.assert_allclose(c["mosaic_base_widths"], widths)
        np.testing.assert_allclose(c["mosaic_widths"][0], [[0, max(widths)], [start, .55]])
        np.testing.assert_allclose(c["mosaic_widths"][1], [[0, max(widths)]])
        clip, next_clip = projects.clips_for(self.doc, "main")
        self.assertEqual(clip["mosaic_widths"], c["mosaic_widths"])
        self.assertEqual(clip["mosaic"], c["mosaic"])
        self.assertNotIn("mosaic_widths", next_clip)
        self.assertEqual(self.doc, before)

    def test_multiple_reselections_have_independent_offsets_and_sizes(self):
        first = segment(.4, (.3, .3, .2, .2), size=75,
                        points=[[.4, .02, 0.], [1.6, .14, .12]])
        self.select(first)
        earlier = self.plan()[0]
        self.select(first, segment(1.1, (.6, .2, .2, .3), size=120,
                                   points=[[1.3, -.05, .02]]))
        current = self.plan()[0]
        self.assertTrue(current["mosaic_adjusted"] and current["mosaic_reduced"])
        path = current["mosaic"][0]
        np.testing.assert_allclose(at(path, .8), [.385, .365, .15, .15])
        for t in (.4, .55, .92, 1.099999):
            np.testing.assert_allclose(at(path, t), at(earlier["mosaic"][0], t), atol=1e-6)
        np.testing.assert_allclose(at(path, 1.1), [.53, .19, .24, .36])
        np.testing.assert_allclose(current["mosaic_widths"][0][1:], [[.4,.15],[1.1,.24]])

    def test_lost_tracking_covers_the_gap_until_reacquired(self):
        lost = segment(.4, path=[[.4, .1, .1, .3, .3], [.899999, .15, .12, .3, .3],
                                 [.9, 0, 0, 1, 1], [2., 0, 0, 1, 1]], lost=.9)
        self.select(lost, segment(1.25))
        c = self.plan()[0]
        self.assertTrue(c["mosaic_partial"] and c["mosaic_review"])
        self.assertFalse(c["mosaic_full"])
        path = c["mosaic"][0]
        np.testing.assert_allclose(at(path, .899999), [.15, .12, .3, .3])
        for t in (.9, 1., 1.249999):
            np.testing.assert_allclose(at(path, t), [0, 0, 1, 1])
        np.testing.assert_allclose(at(path, 1.25), [.32, .24, .46, .3])
        np.testing.assert_allclose(c["mosaic_widths"][0][1:], [[.4,.3],[.9,1],[1.25,.46]])
        # A new selection before that loss must discard the old loss event.
        self.select(lost, segment(.7))
        repaired = self.plan()[0]
        self.assertFalse(repaired["mosaic_partial"])
        np.testing.assert_allclose(repaired["mosaic_widths"][0][1:], [[.4,.3],[.7,.46]])
        np.testing.assert_allclose(at(repaired["mosaic"][0], 1.), [.32, .24, .46, .3])

    def test_zero_time_and_each_owners_independent_width(self):
        self.select(segment(0., (.4, .25, .1, .25)))
        key_b = self.base["mosaic_keys"][1]
        self.doc["settings"]["mosaic_styles"]["b"] = {"retracks":{"s":{key_b:[segment(.8)]}}}
        c = self.plan()[0]
        self.assertEqual(c["mosaic_widths"][0], [[0., .1]])
        self.assertEqual(c["mosaic"][0], [[0., .4, .25, .1, .25]])
        self.assertAlmostEqual(c["mosaic_widths"][1][0][1], .18*1.72)
        self.assertEqual(c["mosaic_widths"][1][1], [.8, .46])

    def test_stale_keys_never_follow_a_different_path_or_person(self):
        key_b = self.base["mosaic_keys"][1]
        self.spec["retracks"] = {"s": {key_b:[segment(.55)], "0"*16:[segment(7.)]}}
        self.assertEqual(self.plan()[0], self.base)
        self.select(segment(.6))
        self.shot["tracks"]["a"][0][1] += .02
        changed = self.plan()[0]
        self.assertNotEqual(changed["mosaic_keys"][0], self.key)
        self.assertNotIn("mosaic_widths", changed)
        self.spec.clear()
        self.assertEqual(self.plan()[0], changed)

    def test_same_owners_two_candidates_do_not_depend_on_list_order(self):
        self.shot["people"] = ["a"]
        first, second = self.base["mosaic"]
        self.select(segment(.45))
        with patch.object(mosaic._Views, "locate", return_value=([second, first], True)):
            c = self.plan()[0]
        self.assertEqual(c["mosaic_owners"], ["a", "a"])
        self.assertEqual(c["mosaic"][0], second)
        self.assertEqual(c["mosaic"][1][-1], segment(.45)["path"][0])
        self.assertEqual(len(c["mosaic_widths"][0]), 1)
        self.assertEqual(len(c["mosaic_widths"][1]), 2)

    def test_shared_whole_frame_protection_cannot_be_cleared_by_one_box(self):
        self.shot["tracks"].pop("a")
        fallback = self.plan()[0]
        self.key = fallback["mosaic_keys"][0]
        self.select(segment(.5))
        self.assertEqual(self.plan()[0], fallback)
        self.shot["people"] = ["a"]
        c = self.plan()[0]
        self.assertFalse(c["mosaic_full"])
        self.assertTrue(c["mosaic_partial"] and c["mosaic_review"])
        np.testing.assert_allclose(at(c["mosaic"][0], .499999), [0, 0, 1, 1])
        np.testing.assert_allclose(at(c["mosaic"][0], .5), [.32, .24, .46, .3])

    def test_segment_start_is_end_exclusive_on_decimal_shot_boundaries(self):
        self.shot["end"] = 4.4
        self.shot["tracks"] = {p: path[:7] for p,path in self.shot["tracks"].items()}
        self.key = self.plan()[0]["mosaic_keys"][0]
        self.select(segment(1.399999))
        self.assertTrue(self.plan()[0]["mosaic_retracked"])
        for value in (segment(1.4), segment(.5, points=[[1.400001, 0, 0]]),
                      segment(.5, path=[[.5, .1, .1, .1, .1], [1.400001, 0, 0, 1, 1]])):
            self.select(value)
            with self.subTest(segment=value), self.assertRaises(ValueError):
                self.plan()


class TestReselectionValidation(unittest.TestCase):
    def validate(self, groups):
        mosaic.validate_styles({"a":{"retracks":groups}}, ["a"], {"s"})

    def test_structure_count_order_and_clock_precision(self):
        key = "0123456789abcdef"
        good = [segment(i/10) for i in range(32)]
        self.validate({"s": {f"{n:016x}":good for n in range(64)}})
        bad = [None, [], {"alt":{}}, {"s":[]}, {"s":{key.upper():good}},
               {"s":{f"{n:016x}":good for n in range(65)}}]
        for groups in bad:
            with self.assertRaises(ValueError):
                self.validate(groups)
        precise = segment(.5, path=[[.5, 0, 0, .1, .1], [.7000001, 0, 0, 1, 1]])
        for cases in ([], None, good+[segment(3.2)], good[::-1], [segment(0.)]*2,
                      [segment(.0000004)], [precise], [dict(precise, lost=.7000001)]):
            with self.subTest(segments=cases), self.assertRaises(ValueError):
                self.validate({"s": {key:cases}})

    def test_reject_out_of_frame_incomplete_or_unprotected_tails(self):
        rows = [[.2, .1, .2, .3, .3], [.7, 0, 0, 1, 1], [1., 0, 0, 1, 1]]
        valid = segment(.2, path=rows, lost=.7)
        self.validate({"s":{"a"*16:[valid]}})
        for invalid in [None, {}, dict(valid, raw=True), dict(valid, path=[]),
                        dict(valid, size=74), dict(valid, size=True), dict(valid, start=.1),
                        dict(valid, lost=.2), dict(valid, lost=.5), dict(valid, lost=float("nan")),
                        dict(valid, points=[[.1, 0, 0]]), dict(valid, points=[[.7, 0, 0]]),
                        dict(valid, path=rows[:2]+[[.8, .1, .1, .3, .3]]),
                        dict(valid, path=rows[:2]+[[.7, 0, 0, 1, 1]]),
                        segment(0, (-.1, .2, .4, .5)), segment(0, (.8, .2, .25, .5)),
                        segment(0, (.1, .8, .5, .21)), segment(0, (.1, .2, 0, .1)),
                        segment(0, (0, 0, float("inf"), 1)), segment(0, (0, 0, 1, False))]:
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                self.validate({"s":{"a"*16:[invalid]}})
