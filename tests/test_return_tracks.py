"""Regression cases for same-clothing occlusions and camera changes."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from algorithms.detection import return_tracks as rt
from algorithms.optimization import mosaic
from algorithms.video._mosaic_styles import validate_absent


def head(x, score=.7, h=100, tint=4):
    return [.82, x, 220, h*.8, h, 60, .4, tint, 98, 90, .8, 192, score]


def shot():
    return dict(id="s", role="main", start=3., end=5., people=["rival"], tracks={},
                guard=True, guard_ids=["target"], hold=["body"], hold_ids={"b": ["target"]})


class ReturnTracks(unittest.TestCase):
    def test_near_recovers_before_first_match_without_jumping_cameras(self):
        frames = [[head(230+i*3, .73 if i >= 16 else 0), head(920, .12)] for i in range(30)]
        trace = rt._near(frames, 5, 30)
        self.assertEqual(set(trace), set(range(5, 30)))
        self.assertEqual(trace[5][1], 245)

    def test_one_vote_or_two_possible_faces_cannot_restart(self):
        self.assertFalse(rt._near([[head(80)], [], []], 0, 3))
        self.assertFalse(rt._near([[head(80), head(550)]]*10, 0, 10))

    def test_short_height_dip_keeps_the_chin(self):
        _, _, rows = rt._piece([(0, head(700)), (1, head(700, h=55)), (2, head(700))], 0., 1.)
        self.assertAlmostEqual(rows[1][4], rows[0][4])
        self.assertGreater(rows[1][2]+rows[1][4], rows[0][2]+rows[0][4])

    def test_similar_distant_candidates_abstain(self):
        tiny = [[head(100, 0, 16), head(300, 0, 16)] for _ in range(28)]
        self.assertEqual(rt._distant(tiny, 0, 28, head(100)), [])
        self.assertEqual(len(rt._distant([r[:1] for r in tiny], 0, 28, head(100))), 1)

    def test_gap_requires_repeated_competitors_and_flanking_anchors(self):
        frames = [[] for _ in range(100)]
        spans = [(i, i+25, {i: head(700)} if i in (0, 75) else {}, []) for i in range(0, 100, 25)]
        cuts = [0., 2.5, 5., 7.5, 10.]
        with patch("algorithms.detection.mask_links._conflicts", return_value={"target": {"r"}}), \
                patch.object(rt, "_others", return_value={"r", "s"}):
            self.assertEqual(rt._away([], "target", cuts, spans, frames), {1, 2})
            self.assertFalse(rt._away([], "target", cuts, spans[:-1], frames))
            frames[60] = [head(510)]
            self.assertFalse(rt._away([], "target", cuts, spans, frames))

    def test_no_track_does_not_imply_absence(self):
        s = shot()
        self.assertFalse(rt._split([s], "target", []))
        self.assertFalse(rt._split([s], "target", [(3., 4.9, None)]))
        self.assertEqual(rt._split([s], "target", [(3., 5., None)]), {"s": [{"away": True}]})
        s.update(observed={"target": [.5]}, tracks={"target": [[.5, .1, .1, .1, .1]]})
        self.assertFalse(rt._split([s], "target", [(3., 5., None)]))
        self.assertFalse(rt._split([s], "target", [(3., 5., [[3., .6, .2, .2, .2]])]))

    def test_cut_in_editor_shot_has_separate_masks_and_precise_gaps(self):
        rows = rt._split([shot()], "target", [
            (3.25, 4.2, [[3.3, .2, .1, .2, .1]]), (4.2, 6., [[4.4, .8, .1, .2, .1]])])["s"]
        self.assertEqual(rows[0]["absent"], [[0., .25], [1.2, 2.]])
        self.assertEqual(rows[1]["absent"], [[0., 1.2]])
        validate_absent([row["absent"] for row in rows], 2, 2.)

    def test_only_automatic_single_owner_warnings_can_be_cleared(self):
        raw = shot()
        raw["return_masks"] = {"target": [{"away": True}]}
        views = SimpleNamespace(raw={"s": raw}, manual=set(), blocked={"target"})
        s = deepcopy(raw)
        mosaic._return_paths(views, s, ["target"], {})
        self.assertEqual(s["return_away"], "target")
        self.assertFalse(s.get("hold") or s.get("guard"))
        self.assertTrue(raw["guard"])
        for edit in (dict(guard_reason="portrait"), dict(people=["target"]),
                     dict(mask_links={"target": {"target": "rival"}}), dict(role="alt"),
                     dict(hold_ids={"b": ["other"]})):
            s = dict(raw, **edit)
            mosaic._return_paths(views, s, ["target"], {})
            self.assertTrue(s["guard"])
        for manual, blocked in (({"s"}, {"target"}), (set(), {"target", "other"})):
            views.manual, views.blocked = manual, blocked
            s = deepcopy(raw)
            mosaic._return_paths(views, s, ["target"], {})
            self.assertTrue(s["guard"])

    def test_manual_position_keys_must_match(self):
        path = [[0., .1, .1, .2, .2]]
        rows = [dict(path=path, absent=[], resumed=[])]
        views = SimpleNamespace(raw={"s": {"return_masks": {"target": rows}}},
                                manual=set(), blocked={"target"})
        refs = {"target": {"offsets": {"s": {"unrelated": []}}}}
        self.assertIsNone(mosaic._return_paths(views, shot(), ["target"], refs))
        refs["target"]["offsets"]["s"] = {mosaic.path_key(path): []}
        self.assertEqual(mosaic._return_paths(views, shot(), ["target"], refs), rows)

    def test_missing_local_model_leaves_import_intact(self):
        doc = dict(videos=[dict(role="main", duration=40, height=720, width=1280)], shots=[shot()])
        original = deepcopy(doc)
        with patch.object(rt.return_evidence, "candidates", return_value=[{}]), \
                patch.object(rt.return_evidence, "collect", side_effect=ImportError):
            rt.prepare(doc, Path("."), Mock())
        self.assertEqual(doc, original)

