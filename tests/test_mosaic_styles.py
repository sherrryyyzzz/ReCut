"""Mask sizing, style ownership and read-only preview samples on synthetic shots."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

from algorithms.optimization import mosaic
from backend import projects


def track(x, width=.1):
    return [[i / 10, x, .3, width, .16] for i in range(10)]


class TestMaskSizes(unittest.TestCase):
    def test_resize_centers_and_clips_to_all_four_edges(self):
        original = [[0., .4, .4, .1, .2], [.3, .01, .01, .3, .4],
                    [.4, .8, .9, .2, .1], [.7, 0., 0., 1., 1.]]
        path = deepcopy(original)
        self.assertEqual(mosaic.resize_path(path, 180), [
            [0., .36, .32, .18, .36], [.3, 0., 0., .43, .57],
            [.4, .72, .86, .28, .14], [.7, 0., 0., 1., 1.],
        ])
        small = mosaic.resize_path(path, 75)
        self.assertEqual(small[0], [0., .4125, .425, .075, .15])
        self.assertEqual(small[-1], original[-1])
        self.assertEqual(mosaic.resize_path(path, 100), original)
        self.assertEqual(path, original)

    def test_supported_presets_and_inclusive_limits(self):
        for style in ("pixel", "coarse", "blur", "black", "smile", "kitten", "image:"+"b"*32):
            for lo, hi, strength in ((75, 180, 60), (180, 75, 200)):
                with self.subTest(style=style, size=lo, strength=strength):
                    spec = dict(style=style, size=lo, sizes={"one":hi}, strength=strength)
                    mosaic.validate_styles({"a":spec}, ["a"], {"one"})

    def test_reject_non_integer_ranges_and_invalid_style_or_shot(self):
        bad_specs = [None, [], {"path":"elsewhere.png"}, {"style":None}, {"style":"unknown"},
                     {"style":"image:"+"A"*32}, {"style":"image:"+"f"*31}, {"style":"../smile"},
                     {"sizes":[]}, {"sizes":{"alt":100}}, {"sizes":{"one":181}}]
        for n in (74, 181, 100.0, True, "90", None):
            bad_specs.extend(({"size":n}, {"sizes":{"one":n}}))
        bad_specs.extend({"strength":n} for n in (59, 201, 100., False, None, "100"))
        for styles in [[], {"nonselected":{}}, *({"a":spec} for spec in bad_specs)]:
            with self.subTest(styles=styles), self.assertRaises(ValueError):
                mosaic.validate_styles(styles, ["a"], {"one"})


class TestMaskStylePlans(unittest.TestCase):
    def setUp(self):
        self.doc = doc = projects.make("fixture", "两人访谈")
        doc["people"] = [dict(id=p, name=p) for p in ("a", "b", "c", "d")]
        doc["videos"] = [dict(id=v, source=v+".mp4") for v in ("main", "alt")]
        # Intentionally reverse the order of the people, tracks and style keys.
        self.first = dict(id="one", role="main", video="main", event="interview",
                          start=0., end=1., people=["b", "a"], exclude=False,
                          tracks={"a":track(.22), "b":track(.66)}, incomplete={}, tracking={"frames":30})
        self.second = dict(deepcopy(self.first), id="two", start=1., end=2.)
        self.alt = dict(id="alt", role="alt", video="alt", event="interview",
                        start=0., end=1., people=[], exclude=False)
        doc["shots"] = [self.first, self.second, self.alt]
        self.state = doc["settings"]
        self.state.update(blocked=["b", "a"], mosaic=["b", "a"], mosaic_styles={})

    def plan(self):
        return projects.public(self.doc)["plan"]

    def test_local_size_wins_only_for_that_person_and_shot(self):
        first, second = self.plan()
        self.state["mosaic_styles"] = {
            "b":dict(style="black", size=180, strength=60),
            "a":dict(style="blur", size=150, sizes={"one":75}, strength=160),
        }
        before = deepcopy(self.doc)
        planned = self.plan()
        clips = projects.clips_for(self.doc)
        for c, base, clip, scale in zip(planned, (first, second), clips, (75, 150), strict=True):
            self.assertEqual(c["mosaic_owners"], ["a", "b"])
            a, b = c["mosaic"]
            self.assertLess(a[0][1], b[0][1])
            self.assertEqual(a, mosaic.resize_path(base["mosaic"][0], scale))
            self.assertEqual(b, mosaic.resize_path(base["mosaic"][1], 180))
            self.assertEqual(c["mosaic_review"], scale < 100)
            self.assertEqual(c["mosaic_reduced"], scale < 100)
            self.assertEqual(clip["mosaic"], c["mosaic"])
            self.assertEqual(clip["mosaic_styles"], [{"kind":"blur", "strength":160}, {"kind":"black"}])
        self.assertEqual(self.doc, before)

    def test_owner_repeat_for_two_possible_positions_of_one_person(self):
        def candidate(person, x):
            return dict(id="track-"+person, person=person, method="review", possible=["a"],
                        path=dict(support=[[0., 1.]], points=track(x, .18)))
        self.first.update(people=["b"], face_people=["b"], tracks={"b":track(.66)},
                          bodies=[candidate("c", .06), candidate("d", .36)])
        self.state["mosaic_styles"] = {"a":dict(style="coarse", strength=170)}
        entry = self.plan()[0]
        self.assertEqual(entry["mosaic_people"], ["a", "b"])
        self.assertEqual(entry["mosaic_owners"], ["a", "a", "b"])
        self.assertEqual(len(entry["mosaic"]), 3)
        self.assertTrue(entry["mosaic_review"])
        self.assertEqual(projects.clips_for(self.doc)[0]["mosaic_styles"],
                         [{"kind":"coarse", "strength":170}]*2 + [{"kind":"pixel"}])

    def test_missing_second_track_keeps_full_frame_and_fallback_owner(self):
        self.first["tracks"].pop("b")
        self.state["mosaic_styles"] = {"a":{"style":"blur", "size":75}, "b":{"style":"black", "size":75}}
        c = self.plan()[0]
        self.assertTrue(c["mosaic_full"] and c["mosaic_review"])
        self.assertFalse(c["mosaic_partial"] or c["mosaic_reduced"])
        self.assertEqual(c["mosaic_owners"], ["b"])
        self.assertEqual(c["mosaic_people"], ["a", "b"])
        self.assertEqual(c["mosaic"], [[[0., 0., 0., 1., 1.]]])
        self.assertEqual(projects.clips_for(self.doc)[0]["mosaic_styles"], [{"kind":"black"}])

    def test_full_coverage_from_enlargement_is_not_a_tracking_gap(self):
        rows = [[i / 10, .2, .33, .6, .4] for i in range(10)]
        self.first.update(people=["a"], tracks={"a":rows})
        self.assertLess(self.plan()[0]["mosaic"][0][0][4], 1.)
        self.state["mosaic_styles"] = {"a":{"size":180}}
        c = self.plan()[0]
        self.assertTrue(all(r[1:] == [0., 0., 1., 1.] for r in c["mosaic"][0]))
        self.assertFalse(c["mosaic_partial"] or c["mosaic_full"] or c["mosaic_review"])

    def test_shrinking_partial_track_preserves_unknown_frames(self):
        self.second["end"] = 4.
        self.second["people"] = ["a"]
        self.second["tracks"] = {"a":[[t+1, *box] for t, *box in track(.2)]}
        baseline = self.plan()[1]["mosaic"][0]
        self.state["mosaic_styles"] = {"a":{"size":75}}
        c = self.plan()[1]
        self.assertTrue(c["mosaic_partial"] and c["mosaic_review"] and c["mosaic_reduced"])
        self.assertFalse(c["mosaic_full"])
        for raw, small in zip(baseline, c["mosaic"][0], strict=True):
            if raw[3:] == [1., 1.]:
                self.assertEqual(small, raw)
            else:
                self.assertLess(small[3], raw[3])

    def test_style_resolution_stays_server_side(self):
        token = "image:" + "7"*32
        self.state["mosaic_styles"] = {"a":{"style":token}, "b":{"style":"kitten"}}
        def resolve(project, style):
            self.assertEqual(project, self.doc["id"])
            return Path("private") / ("custom.png" if style == token else "kitten.png")
        with patch("backend.mask_assets.image_path", side_effect=resolve) as lookup:
            public = projects.public(self.doc)
            lookup.assert_not_called()
            self.assertNotIn("private", str(public))
            clip = projects.clips_for(self.doc)[0]
            self.assertEqual(clip["mosaic_styles"], [
                {"kind":"image", "path":str(Path("private") / "custom.png")},
                {"kind":"image", "path":str(Path("private") / "kitten.png")}])
            self.assertEqual(lookup.call_count, 2)

    def test_samples_are_read_only_and_unscaled_for_only_the_selected_target(self):
        baseline = self.plan()[0]
        self.state.update(overrides={"two":"alt"}, mosaic_styles={
            "a":dict(size=160, sizes={"one":75}), "b":dict(style="black", size=135)})
        before = deepcopy(self.doc)
        with patch.object(projects, "save", side_effect=AssertionError("unexpected save")):
            sample, = projects.mask_samples(self.doc, "a")
        self.assertEqual(sample["id"], "one")
        self.assertEqual(sample["mosaic_owners"], ["a", "b"])
        self.assertEqual(sample["mosaic"][0], baseline["mosaic"][0])
        self.assertEqual(sample["mosaic"][1], mosaic.resize_path(baseline["mosaic"][1], 135))
        sample["mosaic"][0][0][1] = 0.
        self.assertEqual(self.doc, before)
        self.assertEqual(self.plan()[1]["action"], "replace")
        self.assertNotIn("mosaic", projects.clips_for(self.doc)[1])

    def test_trying_mosaic_from_avoid_mode_keeps_user_choices_unchanged(self):
        self.state.update(blocked=["a"], mosaic=[], overrides={"one":"skip"})
        before = deepcopy(self.doc)
        self.assertEqual([c["id"] for c in projects.mask_samples(self.doc, "a")], ["one", "two"])
        self.assertEqual(self.doc, before)
        self.assertEqual(self.plan()[0]["action"], "skip")
        with self.assertRaises(ValueError):
            projects.mask_samples(self.doc, "not-a-person")

    def test_export_rejects_unmatched_or_unrelated_path_owners(self):
        shots, plan = projects.decisions(self.doc)
        for owners in (["a"], ["a", "c"]):
            bad = [dict(plan[0], mosaic_owners=owners), plan[1]]
            with patch.object(projects, "decisions", return_value=(shots, bad)):
                with self.subTest(owners=owners), self.assertRaises(ValueError):
                    projects.clips_for(self.doc)

    def test_default_pixel_style_uses_the_original_render_contract(self):
        self.state["mosaic_styles"] = {"a":{"style":"pixel", "strength":100}, "b":{}}
        for clip in projects.clips_for(self.doc):
            self.assertIn("mosaic", clip)
            self.assertNotIn("mosaic_styles", clip)
        for bad in ({"a":{"sizes":{"alt":100}}}, {"c":{}}, {"a":{"size":200}}):
            self.state["mosaic_styles"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                projects.clips_for(self.doc)
