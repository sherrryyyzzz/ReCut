"""Numeric checks for ReCut's on-device cut review. All data is synthetic."""
from copy import deepcopy
import unittest

from algorithms.optimization.continuity import analyze_continuity, transition_score


BLACK = [0, 0, 0] * 48
WHITE = [255, 255, 255] * 48
SPLIT = ([0, 0, 0] * 4 + [255, 255, 255] * 4) * 6


def shot(sid, head=BLACK, tail=BLACK, duration=2, role="main", **extra):
    return dict(id=sid, start=12., end=12. + duration, head=head, tail=tail, role=role, **extra)


def keep(sid):
    return dict(id=sid, use=sid, action="keep")


def compare(a, b):
    return analyze_continuity([shot("a", tail=a), shot("b", head=b)], [keep("a"), keep("b")])


class ContinuityTests(unittest.TestCase):
    def test_uses_only_adjacent_edges(self):
        a, b = shot("a", BLACK, WHITE), shot("b", WHITE, WHITE)
        self.assertEqual(transition_score(a, b), 100)
        self.assertEqual(transition_score(b, a), 0)
        data = compare(BLACK, WHITE)
        cut = data["cuts"][0]
        self.assertEqual((data["original"], data["edited"], cut["baseline"]), (0, 0, 0))
        self.assertEqual((cut["brightness"], cut["structure"], cut["color"]), (0, 100, 100))
        self.assertEqual(cut["method"], "rgb")
        self.assertIn("亮度", cut["reason"])
        self.assertFalse(cut["changed"])
        self.assertEqual(data["warnings"], 1)

    def test_hue_and_layout_explanations(self):
        hue = compare([255, 0, 0] * 48, [0, 0, 255] * 48)["cuts"][0]
        self.assertEqual(hue["color"], 0)
        self.assertEqual(hue["structure"], 100)
        self.assertIn("色彩", hue["reason"])
        swap = compare(SPLIT, [255 - x for x in SPLIT])["cuts"][0]
        self.assertEqual((swap["brightness"], swap["structure"], swap["color"]), (100, 0, 100))
        self.assertIn("布局", swap["reason"])

    def test_replacement_origin_id_timing_and_relative_drop(self):
        shots = [shot("a"), shot("b"), shot("c"), shot("x", [55] * 144, duration=3.5, role="alt")]
        plan = [keep("a"), {"id": "b", "use": "x", "action": "replace"}, keep("c")]
        old = deepcopy((shots, plan))
        result = analyze_continuity(shots, plan)
        self.assertEqual(old, (shots, plan))
        first, second = result["cuts"]
        self.assertEqual((first["before"], first["after"], first["source_after"]), ("a", "b", "x"))
        self.assertEqual(first["baseline"], 100)
        self.assertEqual(first["score"], 78)
        self.assertIn("下降", first["warning"])
        self.assertTrue(first["changed"])
        self.assertEqual(second["time"], 5.5)
        self.assertEqual(second["warning"], "")
        self.assertEqual(result["duration_changes"][0]["delta"], 1.5)
        self.assertEqual((result["duration_before"], result["duration_after"]), (6, 7.5))
        self.assertEqual((result["original"], result["edited"]), (100, 89))

    def test_skip_creates_new_cut_without_baseline(self):
        plan = [keep("a"), dict(id="b", use=None, action="skip"), keep("c")]
        value = analyze_continuity([shot("a"), shot("b"), shot("c", WHITE)], plan)
        self.assertEqual(len(value["cuts"]), 1)
        self.assertEqual(len(value["original_cuts"]), 2)
        cut = value["cuts"][0]
        self.assertEqual((cut["before"], cut["after"]), ("a", "c"))
        self.assertTrue(cut["changed"])
        self.assertIsNone(cut["baseline"])
        self.assertEqual(value["duration_delta"], -2.)
        self.assertIn("跳过", value["duration_reason"])

    def test_crop_tracks_both_boundaries_using_local_times(self):
        shots = [shot("a"), shot("b", SPLIT, SPLIT), shot("c", WHITE)]
        crop = {"size": .5, "points": [[0, 0., 0.], [2, .5, .5]]}
        row = dict(id="b", use="b", action="crop", crop=crop)
        result = analyze_continuity(shots, [keep("a"), row, keep("c")])
        self.assertEqual(result["edited"], 100)
        self.assertLess(result["original"], 40)
        self.assertEqual(result["duration_changes"], [])
        self.assertTrue(all(c["changed"] for c in result["cuts"]))
        self.assertEqual(result["warnings"], 0)
        self.assertEqual(transition_score(shots[0], shots[1], None, crop), 100)
        self.assertEqual(transition_score(shots[1], shots[2], crop), 100)
        reverse = {"size": .5, "points": [[.25, .5, .5], [1.8, 0., 0.]]}
        self.assertEqual(transition_score(shots[1], shots[2], reverse), 0)
        self.assertEqual(transition_score(shots[0], shots[1], None, reverse), 0)

    def test_crop_interpolation_and_malformed_crop(self):
        # The bottom half is white. At t=2 the window covers one black row
        # and two white rows, upsampled to 2 black + 4 white rows.
        vertical = [0] * 72 + [255] * 72
        a, b = shot("a", tail=vertical), shot("b", head=[0] * 48 + [255] * 96)
        path = {"size": .5, "points": [[0., 0, 0], [3., .5, .5]]}
        self.assertEqual(transition_score(a, b, path), 100)
        self.assertIsNone(transition_score(a, b, {"size": 0, "points": []}))
        self.assertIsNone(transition_score(a, b, {"size": .7, "points": [[0, float("nan"), 0]]}))

    def test_legacy_feature_fallback_and_unavailable_scores(self):
        shots = [shot("a", tail=None, feature=[0, 4]), shot("b", head=[], tail=None, feature=[0, .5]),
                 shot("c", head=[999] * 144, feature=[0, 0])]
        result = analyze_continuity(shots, [keep("a"), keep("b"), keep("c")])
        old, empty = result["cuts"]
        self.assertEqual((old["score"], old["method"], old["color"]), (100, "feature", None))
        self.assertEqual((empty["score"], empty["method"]), (None, "none"))
        self.assertTrue(empty["warning"])
        self.assertEqual((result["edited"], result["measured"]), (100, 1))
        result = analyze_continuity(shots[:2], [keep("a"), dict(id="b", use="b", action="crop",
                                    crop={"size": .5, "points": [[0, .2, .2]]})])
        self.assertIn("裁切", result["cuts"][0]["warning"])
        self.assertIsNone(transition_score({"feature": [1]}, {"feature": [1, 0]}))

    def test_no_shots_or_no_cut_does_not_invent_a_score(self):
        for items, plan in [([], []), ([shot("m")], [keep("m")]),
                            ([shot("m")], [dict(id="m", use=None, action="skip")])]:
            result = analyze_continuity(items, plan)
            self.assertIsNone(result["original"])
            self.assertIsNone(result["edited"])
            self.assertFalse(result["cuts"])
            self.assertEqual(result["measured"], 0)


if __name__ == "__main__":
    unittest.main()
