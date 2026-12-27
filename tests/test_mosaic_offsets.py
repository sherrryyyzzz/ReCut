"""Manual corrections remain relative to the detected, per-shot motion."""
from copy import deepcopy
import hashlib
import json
import unittest
from unittest.mock import patch

from algorithms.optimization import mosaic
from backend import projects


class OffsetGeometryTests(unittest.TestCase):
    def test_two_corrections_preserve_motion_and_add_samples(self):
        path = [[.1, .1, .2, .18, .22], [.5, .3, .3, .22, .18], [.9, .4, .4, .26, .14]]
        points = [[.3, .08, .04], [.7, -.04, -.02]]
        before = deepcopy((path, points))
        self.assertEqual(mosaic.offset_path(path, points), [
            [.1, .18, .24, .18, .22],
            [.3, .28, .29, .20, .20],
            [.5, .32, .31, .22, .18],
            [.7, .31, .33, .24, .16],
            [.9, .36, .38, .26, .14],
        ])
        self.assertEqual((path, points), before)
        self.assertEqual(mosaic.offset_path(path, []), path)

    def test_holds_source_endpoints_and_a_single_offset(self):
        still = [[.2, .3, .3, .3, .4]]
        self.assertEqual(mosaic.offset_path(still, [[.1, .1, .1], [.5, -.1, -.1]]), [
            [.1, .4, .4, .3, .4], [.2, .35, .35, .3, .4], [.5, .2, .2, .3, .4]])
        moving = [[0, .2, .2, .3, .4], [1, .4, .3, .3, .4]]
        self.assertEqual(mosaic.offset_path(moving, [[.5, .1, -.1]]), [
            [0, .3, .1, .3, .4], [.5, .4, .15, .3, .4], [1, .5, .2, .3, .4]])

    def test_clamps_without_shrinking_at_all_four_edges(self):
        path = [[0, .2, .2, .3, .4], [1, .4, .3, .2, .6]]
        self.assertEqual(mosaic.offset_path(path, [[0, -1, 1], [1, 1, -1]]), [
            [0, 0., .6, .3, .4], [1, .8, 0., .2, .6]])

    def test_whole_frame_rows_and_safety_transitions_remain_intact(self):
        path = [[0, .1, .2, .2, .4], [.1, 0., 0., 1., 1.],
                [.9, 0., 0., 1., 1.], [1., .5, .3, .2, .3]]
        shifts = [[t, .05, .02] for t in (0., .05, .1, .5, .95, 1.)]
        self.assertEqual(mosaic.offset_path(path, shifts), [
            [0., .15, .22, .2, .4], path[1], path[2], [1., .55, .32, .2, .3]])
        self.assertEqual(mosaic.offset_path([path[1]], shifts), [path[1]])

    def test_corrections_share_the_renderers_microsecond_clock(self):
        rows = [[0., .1, .1, .2, .3]]
        shifts = [[.33333331, .1, .2], [.33333332, .12345678, .12345678]]
        self.assertEqual(mosaic.offset_path(rows, shifts), [
            [0., .223457, .223457, .2, .3], [.333333, .223457, .223457, .2, .3]])


class OffsetValidationTests(unittest.TestCase):
    key = "0123456789abcdef"

    def validate(self, offsets):
        mosaic.validate_styles({"a": dict(offsets=offsets)}, ["a"], {"s"})

    def test_bounds_and_limits(self):
        points = [[i/128, -1., 1.] for i in range(128)]
        self.validate({"s": {f"{i:016x}": points for i in range(64)}})
        self.validate({"s": {self.key: []}})
        self.validate({})
        with self.assertRaises(ValueError):
            self.validate({"s": {f"{i:016x}": [] for i in range(65)}})
        with self.assertRaises(ValueError):
            self.validate({"s": {self.key: points + [[1., 0., 0.]]}})

    def test_malformed_offsets_and_keys(self):
        for value in (None, [], {"alt": {}}, {"s": None}, {"s": []},
                      {"s": {None: []}}, {"s": {self.key.upper(): []}},
                      {"s": {self.key[:-1]: []}}, {"s": {self.key+"0": []}}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.validate(value)

    def test_bad_numbers_shape_or_order(self):
        for value in (None, {}, [None], [[1, 0]], [[1, 0, 0, 0]], [[0, False, 0]],
                      [[True, 0, 0]], [["0", 0, 0]], [[-1, 0, 0]], [[0, 1.001, 0]],
                      [[0, 0, -1.001]], [[float("nan"), 0, 0]], [[0, float("inf"), 0]],
                      [[0, 0, -float("inf")]], [[0, .1, .1], [0, 0, 0]],
                      [[1, .1, .1], [.5, 0, 0]]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.validate({"s": {self.key: value}})


class OffsetPlanTests(unittest.TestCase):
    def setUp(self):
        self.doc = doc = projects.make("synthetic", "访谈")
        doc["people"] = [dict(id=p, name=p) for p in ("a", "b")]
        doc["videos"] = [dict(id="camera", source="main.mp4", role="main")]
        self.shot = dict(id="s", role="main", video="camera", start=3., end=4.,
                         people=["b", "a"], event="", exclude=False, incomplete={},
                         tracks={p: [[i/10, x+i*.008, .2, .1, .16] for i in range(10)]
                                 for p,x in (("a", .25), ("b", .65))})
        doc["shots"] = [self.shot, dict(deepcopy(self.shot), id="other", start=4., end=5.)]
        self.spec = {}
        doc["settings"].update(blocked=["a", "b"], mosaic=["a", "b"],
                               mosaic_styles={"a": self.spec})
        self.base = self.plan()[0]
        self.key = self.base["mosaic_keys"][0]

    def plan(self):
        return projects.public(self.doc)["plan"]

    def test_unscaled_key_ownership_resize_first_and_export(self):
        path = self.base["mosaic"][0]
        canonical = json.dumps(path, separators=(",", ":")).encode("utf8")
        self.assertEqual(self.key, hashlib.sha256(canonical).hexdigest()[:16])
        self.assertEqual(self.base["mosaic_owners"], ["a", "b"])
        self.assertFalse(self.base["mosaic_adjusted"] or self.base["mosaic_review"])
        points = [[.25, .05, -.01], [1., -.08, .04]]
        self.spec.update(style="black", size=120, sizes={"s":150}, offsets={"s": {self.key: points}})
        before = deepcopy(self.doc)
        shot, other = self.plan()
        self.assertEqual(shot["mosaic_keys"], self.base["mosaic_keys"])
        self.assertEqual(shot["mosaic"][0], mosaic.offset_path(mosaic.resize_path(path, 150), points))
        self.assertEqual(shot["mosaic"][1], self.base["mosaic"][1])
        self.assertTrue(shot["mosaic_adjusted"] and shot["mosaic_review"])
        self.assertFalse(other["mosaic_adjusted"])
        self.assertEqual(other["mosaic"][0], mosaic.resize_path(path, 120))
        self.assertEqual(projects.clips_for(self.doc)[0]["mosaic"], shot["mosaic"])
        self.assertEqual(self.doc, before)

    def test_valid_times_only_for_current_track_and_reanalysis(self):
        self.spec.update(offsets={"s": {self.key: [[1.001, .2, 0]]}})
        with self.assertRaises(ValueError):
            self.plan()
        # Reanalysis changed the track. Neither coordinates nor duration
        # validation for an obsolete key can be carried to the new path.
        self.shot["tracks"]["a"][0][1] -= .04
        changed = self.plan()[0]
        self.assertNotEqual(changed["mosaic_keys"][0], self.key)
        self.assertFalse(changed["mosaic_adjusted"] or changed["mosaic_review"])
        self.spec.clear()
        self.assertEqual(self.plan()[0], changed)

    def test_paths_reordered_for_same_owner(self):
        self.shot["people"] = ["a"]
        one, two = self.base["mosaic"]
        self.spec.update(offsets={"s": {self.key: [[0, .03, 0]]}})
        with patch.object(mosaic._Views, "locate", return_value=([two, one], False)):
            c = self.plan()[0]
        self.assertEqual(c["mosaic_owners"], ["a", "a"])
        self.assertEqual(c["mosaic_keys"], self.base["mosaic_keys"][::-1])
        self.assertEqual(c["mosaic"][0], two)
        self.assertEqual(c["mosaic"][1], mosaic.offset_path(one, [[0, .03, 0]]))

    def test_full_fallback_replaces_adjusted_path_and_its_key(self):
        self.spec.update(offsets={"s": {self.key: [[0, .05, 0]]}})
        self.shot["tracks"].pop("b")
        c = self.plan()[0]
        self.assertTrue(c["mosaic_full"] and c["mosaic_review"])
        self.assertFalse(c["mosaic_adjusted"])
        self.assertEqual(c["mosaic_owners"], ["b"])
        self.assertEqual(c["mosaic_keys"], [mosaic.path_key(c["mosaic"][0])])
        self.doc["settings"]["mosaic_styles"]["b"] = {
            "offsets": {"s": {c["mosaic_keys"][0]: [[.25, .5, .5]]}}}
        self.assertEqual(self.plan()[0], c)
        self.doc["settings"]["mosaic_styles"]["b"]["offsets"]["s"][c["mosaic_keys"][0]] = [[2, 0, 0]]
        with self.assertRaises(ValueError):
            self.plan()

    def test_zero_displacements_do_not_mark_identical_motion_as_adjusted(self):
        self.spec.update(offsets={"s": {self.key: [[0., 0., 0.]]}})
        self.assertEqual(self.plan()[0], self.base)
