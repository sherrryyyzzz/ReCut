"""Synthetic moving heads. No model, proxy, or project files required."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from algorithms.detection import mask_links
from algorithms.detection import motion_heads as motion


WIDTH, HEIGHT = 320, 180


def _head(i, confidence=.91, valid=.8):
    # Confidence, center, size, shoulder color offsets and usable fraction.
    return (confidence, 55 + 6*i, 80, 24, 30, 8, 4, valid)


def _document():
    shots = []
    for j in range(3):
        start = 5.25 + j
        # Fragmented background IDs have only one observation per interval.
        tracks = {f"extra{k}": [[0., .02*k, .1, .04, .07]] for k in range(11)}
        tracks["moving"] = [[i/10, (_head(j*10+i)[1]-8)/WIDTH, 70/HEIGHT,
                             16/WIDTH, 20/HEIGHT] for i in range(0, 10, 2)]
        shots.append(dict(id=f"s{j}", start=start, end=start+1, role="main",
                          video="cam", cut="interval", distant_group=True,
                          tracks=tracks, observed={p: [r[0] for r in rows]
                                                   for p, rows in tracks.items()}))
    return dict(videos=[dict(id="cam", proxy="proxy/cam.mp4")], shots=shots)


class MotionHeads(unittest.TestCase):
    def setUp(self):
        self.doc = _document()
        self.frames = [[_head(i)] for i in range(30)]
        self.proxy = Path("virtual.mp4")
        self.enterContext(patch.object(mask_links, "_local", return_value=(self.proxy,)))
        self.network = self.enterContext(patch.object(motion, "_network"))
        self.observe = self.enterContext(patch.object(
            motion, "_observe", return_value=(self.frames, WIDTH, HEIGHT)))

    def prepare(self):
        motion.prepare(self.doc, Path("."), Mock())

    def test_one_path_across_intervals_only_geometry_is_saved(self):
        before = deepcopy(self.doc)
        self.prepare()
        self.observe.assert_called_once_with(self.network.return_value, self.proxy, 5.25, 8.25)
        paths = []
        for shot in self.doc["shots"]:
            masks = shot.pop("motion_masks")
            self.assertEqual(set(masks), {"moving"})
            path = masks["moving"]
            self.assertEqual([p[0] for p in path], [i/10 for i in range(11)])
            paths.append(path)
        for left, right in zip(paths, paths[1:]):
            self.assertEqual(left[-1][1:], right[0][1:])
            self.assertLess(left[0][1], right[0][1])
        self.assertEqual(self.doc, before)

    def test_uncoupled_shots_do_not_share_observations(self):
        for change in (dict(cut="hard"), dict(video="other"), dict(start=6.3),
                       dict(role="alt"), dict(view={"cuts": [.5]})):
            with self.subTest(change=change):
                self.doc = _document()
                self.doc["shots"][1].update(change)
                before = deepcopy(self.doc)
                self.prepare()
                self.assertEqual(self.doc, before)
                self.network.assert_not_called()

    def test_flow_only_track_is_not_a_seed(self):
        for shot in self.doc["shots"]:
            shot["observed"]["moving"] = []
        self.prepare()
        self.network.assert_not_called()

    def test_unavailable_model_leaves_document_unchanged(self):
        before = deepcopy(self.doc)
        self.network.side_effect = FileNotFoundError()
        self.prepare()
        self.network.assert_called_once()
        self.observe.assert_not_called()
        self.assertEqual(self.doc, before)

    def test_weak_or_ambiguous_evidence_preserves_existing_masks(self):
        self.doc["shots"][0]["motion_masks"] = {"previous": [[0., .1, .1, .2, .2]]}
        before = deepcopy(self.doc)
        for name, frames in (
            ("low confidence", [[_head(i, confidence=.4)] for i in range(30)]),
            ("overlapping heads", [[_head(i), _head(i+1)] for i in range(30)]),
            ("no shoulder samples", [[_head(i, valid=0)] for i in range(30)]),
        ):
            with self.subTest(name=name):
                self.observe.return_value = (frames, WIDTH, HEIGHT)
                self.prepare()
                self.assertEqual(self.doc, before)

    def test_constant_motion_wins_over_close_stationary_candidate(self):
        anchors = {i: _head(i) for i in range(30) if not 10 <= i <= 17}
        for i in range(10, 18):
            self.frames[i].insert(0, (.92, 136, 86, 24, 30, 8, 4, .8))
        trace = motion._trace(self.frames, anchors)
        self.assertEqual(trace, {i: _head(i) for i in range(30)})

    def test_brief_occlusion_is_interpolated_with_extra_padding(self):
        anchors = {i: _head(i) for i in range(30) if i < 11 or i > 18}
        self.frames[14:16] = [[], []]
        trace = motion._trace(self.frames, anchors)
        self.assertEqual(set(range(30)) - set(trace), {14, 15})
        boxes = motion._geometry(self.frames, trace, WIDTH, HEIGHT)
        for i in (14, 15):
            x, y, w, h = boxes[i]
            self.assertAlmostEqual((x+w/2)*WIDTH, _head(i)[1])
            self.assertAlmostEqual((y+h/2)*HEIGHT, _head(i)[2])
            self.assertGreater(w, boxes[13, 2])
            self.assertGreater(h, boxes[13, 3])
        self.frames[11:19] = [[] for _ in range(8)]
        self.assertEqual(motion._trace(self.frames, anchors), {})

    def test_missing_two_edge_samples_is_tolerated_but_not_three(self):
        # Both cases retain at least 90% of frames. Only the edge gap changes.
        anchors = {i: _head(i) for i in range(4, 27, 2)}
        for edge in ("start", "end"):
            with self.subTest(edge=edge):
                frames = deepcopy(self.frames)
                gap = [0, 1, 2] if edge == "start" else [29, 28, 27]
                for i in gap[:2]:
                    frames[i] = []
                trace = motion._trace(frames, anchors)
                self.assertEqual(set(range(30)) - set(trace), set(gap[:2]))
                boxes = motion._geometry(frames, trace, WIDTH, HEIGHT)
                x, _, w, _ = boxes[gap[0]]
                self.assertAlmostEqual((x+w/2)*WIDTH, _head(gap[2])[1])
                self.assertGreater(w, boxes[gap[2], 2])
                frames[gap[2]] = []
                self.assertEqual(motion._trace(frames, anchors), {})

    def test_off_grid_split_includes_both_ends_and_clips_to_image(self):
        trace = {i: (.9, x, y, 24, 30, 8, 4, .8)
                 for i, (x, y) in enumerate([(2, 3), (70, 60), (120, 80),
                                             (180, 100), (319, 177)])}
        boxes = motion._geometry([[]]*5, trace, WIDTH, HEIGHT)
        run = [dict(id="a", start=2., end=2.25), dict(id="b", start=2.25, end=2.5)]
        paths = motion._split(run, boxes)
        a, b = paths["a"], paths["b"]
        self.assertEqual([p[0] for p in a], [0., .1, .2, .25])
        self.assertEqual([p[0] for p in b], [0., .05, .15, .25])
        self.assertEqual(a[0][1:3], [0., 0.])
        self.assertEqual(a[-1][1:], b[0][1:])
        np.testing.assert_allclose(a[-1][1:], (boxes[2]+boxes[3])/2, atol=1e-6)
        _, x, y, w, h = b[-1]
        self.assertAlmostEqual(x+w, 1., places=6)
        self.assertAlmostEqual(y+h, 1., places=6)
