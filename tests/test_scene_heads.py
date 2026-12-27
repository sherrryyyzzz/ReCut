"""Synthetic crowded-scene trajectories. No model, proxy or media files."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from algorithms.detection import scene_heads as heads


def _head(x, shade=60, score=.88):
    # Score, centre, size and the seven transient colour cues.
    return [score, x, 210, 64, 80, shade, .4, 4, 92, 88, .6, 120]


def _face(t, x):
    return [t, (x - 22) / 1280, 183 / 720, 44 / 1280, 54 / 720]


def _example():
    frames = [[_head(300 + 4*i), _head(880 - 3*i)] for i in range(20)]
    shots = []
    for start in (0, 2):
        tracks = {p: [_face(i/5, frames[5*start+i][k][1]) for i in range(10)]
                  for k, p in enumerate(("a", "b"))}
        tracks.update({f"extra{k}": [_face(.8, 50 + 70*k)] for k in range(8)})
        shots.append(dict(start=start, end=start+2, id=str(start), role="main",
                          video="cam", cut="interval", distant_group=True,
                          observed={p: [r[0] for r in path] for p, path in tracks.items()},
                          tracks=tracks))
    video = dict(id="cam", role="main", duration=4, width=1280, height=720, proxy="proxy/cam.mp4")
    return dict(videos=[video], shots=shots), frames


class SceneHeads(unittest.TestCase):
    def setUp(self):
        self.doc, self.frames = _example()
        self.shots = self.doc["shots"]
        self.enterContext(patch.object(heads, "_local", return_value=(Path("virtual.mp4"),)))
        self.network = self.enterContext(patch.object(heads.motion_heads, "_network"))
        self.capture = self.enterContext(patch.object(heads.cv2, "VideoCapture"))

    def prepare(self):
        heads.prepare(self.doc, Path("."), Mock())

    def test_visible_neighbour_is_not_a_replacement_during_occlusion(self):
        neighbour = _head(366, shade=104, score=.98)
        frames = [[_head(300), neighbour], [_head(304), neighbour],
                  [neighbour], [neighbour], [neighbour, _head(320)]]
        trace = heads._trace(frames, (300, 210, 54))
        self.assertEqual(trace, {0: _head(300), 1: _head(304), 4: _head(320)})

    def test_short_gap_across_interval_recovers_without_declaring_absence(self):
        original = deepcopy(self.doc)
        for i in (9, 10):
            self.frames[i].pop(0)
        with patch.object(heads, "_observe", return_value=self.frames):
            self.prepare()
        paths = []
        for shot in self.shots:
            masks = shot.pop("return_masks")
            self.assertEqual(set(masks), {"a", "b"})
            row, = masks["a"]
            self.assertEqual(row["absent"], [])
            self.assertEqual(row["resumed"], [])
            self.assertTrue(all(len(p) == 5 for p in row["path"]))
            paths.append(row["path"])
        left, right = paths[0][-1], paths[1][0]
        self.assertEqual((left[0], right[0]), (2., 0.))
        self.assertEqual(left[1:], right[1:])
        self.assertAlmostEqual((left[1] + left[3]/2)*1280, 340, places=2)
        self.assertEqual(self.doc, original)

    def test_shared_suffix_discards_both_on_tie_and_only_loser_on_clear_entry(self):
        shared = {1: _head(350), 2: _head(360)}
        left = {0: _head(300), **shared}
        right = {0: _head(400), **shared}
        self.assertEqual(heads._collisions({"a": left, "b": right}), {"a", "b"})
        right[0] = _head(353)
        self.assertEqual(heads._collisions({"a": left, "b": right}), {"a"})
        del right[2]
        self.assertFalse(heads._collisions({"a": left, "b": right}))

    def test_direct_face_conflict_at_gap_or_nearby_vetoes_even_a_long_path(self):
        trace = {i: row[0] for i, row in enumerate(self.frames)}
        face = self.shots[1]["tracks"]["a"]
        face[2] = _face(.4, 420)
        self.assertIsNone(heads._validated(self.shots, "a", trace, 20))
        # An isolated distant identity error can be tolerated between strong detections.
        face[2] = _face(.4, 900)
        self.assertTrue(heads._validated(self.shots, "a", trace, 20))
        for i in (11, 12, 13):
            with self.subTest(missing=i):
                incomplete = dict(trace)
                del incomplete[i]
                self.assertIsNone(heads._validated(self.shots, "a", incomplete, 20))
        trace[12] = _head(348, score=.4)
        self.assertIsNone(heads._validated(self.shots, "a", trace, 20))

    def test_missing_edges_or_long_interruptions_do_not_fill_the_whole_take(self):
        for keep in (range(2, 20), range(15), [*range(7), *range(13, 20)]):
            with self.subTest(keep=keep):
                trace = {i: self.frames[i][0] for i in keep}
                self.assertIsNone(heads._validated(self.shots, "a", trace, 20))

    def test_hard_cut_needs_returning_background_and_shared_observations(self):
        self.shots[1]["cut"] = "hard"
        dark = np.zeros((27, 48, 3), dtype=np.uint8)
        thumbs = [dark] * 20
        thumbs[10] = dark + 180  # A foreground passer-by at the cut.
        self.assertTrue(heads._same_view(thumbs, self.shots))
        self.assertFalse(heads._same_view(thumbs[:14], self.shots))
        thumbs[14] = dark + 100
        self.assertFalse(heads._same_view(thumbs, self.shots))
        thumbs[14] = dark
        self.shots[1]["observed"] = {"a": [0., .2, .4]}
        self.assertFalse(heads._same_view(thumbs, self.shots))

    def test_existing_masks_and_unconfirmed_second_seed_skip_inference(self):
        for change in ({"return_masks": {"a": [{"away": True}]}},
                       {"motion_masks": {"a": [[0, .3, .3, .2, .2]]}},
                       {"observed": dict(self.shots[0]["observed"], b=[])}):
            with self.subTest(keys=list(change)):
                self.doc, _ = _example()
                self.doc["shots"][0].update(change)
                original = deepcopy(self.doc)
                self.prepare()
                self.network.assert_not_called()
                self.assertEqual(self.doc, original)

    def test_truncated_proxy_releases_capture_and_keeps_original_document(self):
        original = deepcopy(self.doc)
        cap = self.capture.return_value
        cap.grab.side_effect = [True] * 19 + [False]
        cap.get.side_effect = [200*i for i in range(19)]
        image = np.zeros((27, 48, 3), dtype=np.uint8)
        cap.retrieve.return_value = (True, image)
        proposals = [[head[:5] for head in row] for row in self.frames]
        with patch.object(heads.cv2, "resize", return_value=image), \
                patch.object(heads, "_colour", return_value=_head(300)[5:]), \
                patch.object(heads, "_proposals", side_effect=proposals):
            self.prepare()
        self.assertEqual(cap.retrieve.call_count, 19)
        cap.release.assert_called_once()
        self.assertEqual(self.doc, original)

    def test_missing_model_preserves_document(self):
        original = deepcopy(self.doc)
        self.network.side_effect = FileNotFoundError("missing model")
        self.prepare()
        self.network.assert_called_once()
        self.capture.assert_not_called()
        self.assertEqual(self.doc, original)
