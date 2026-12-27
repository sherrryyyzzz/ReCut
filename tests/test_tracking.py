"""Exercise actual optical flow on synthetic texture, with controlled detections."""
import unittest

import cv2
import numpy as np

from algorithms.detection.faces import _assign, _overlaps, _Person
from algorithms.detection.tracking import PersonTracker


class _Observations:
    def __init__(self):
        self.calls = []
        self.visible = {}

    def add(self, frame, t):
        self.calls.append(t)
        self.last_boxes = dict(self.visible)
        return list(self.visible)


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.index = _Observations()
        self.tracker = PersonTracker(self.index)
        rng = np.random.default_rng(807)
        self.tiles = {pid: rng.integers(0, 255, (48, 48, 3), np.uint8)
                      for pid in ("p1", "p2")}

    def frame(self, positions, shape=(240, 320)):
        h, w = shape
        frame = np.full((h, w, 3), 70, np.uint8)
        self.index.visible = {}
        for pid, (x, y) in positions.items():
            frame[y:y + 48, x:x + 48] = self.tiles[pid]
            self.index.visible[pid] = [x / w, y / h, 48 / w, 48 / h]
        return frame

    def test_continuous_multi_person_motion(self):
        for i in range(13):
            frame = self.frame({"p1": (32 + 4*i, 40 + i), "p2": (242 - 3*i, 150 - 2*i)})
            boxes = self.tracker.step(frame, i/30)
            self.assertEqual(self.tracker.detected, {"p1", "p2"} if i % 6 == 0 else set())
            self.assertEqual(set(boxes), {"p1", "p2"})
            for pid, box in boxes.items():
                np.testing.assert_allclose(box, self.index.visible[pid], atol=.003)
        self.assertEqual(len(self.index.calls), 3)

    def test_occlusion_drops_one_track_and_reacquires(self):
        initial = self.frame({"p1": (65, 50), "p2": (200, 70)})
        self.tracker.step(initial, 0)
        occluded = self.frame({"p2": (198, 70)})
        boxes = self.tracker.step(occluded, .04)
        self.assertEqual(set(boxes), {"p2"})
        self.assertEqual(self.tracker.detected, {"p2"})
        self.assertEqual(set(self.tracker.step(occluded, .08)), {"p2"})
        self.assertEqual(self.tracker.detected, set())
        restored = self.frame({"p1": (65, 50), "p2": (200, 70)})
        self.assertEqual(set(self.tracker.step(restored, .24)), {"p1", "p2"})
        self.assertEqual(self.tracker.detected, {"p1", "p2"})

    def test_crossing_rejects_unsupported_identity(self):
        # Hide overlapping faces from the detector to simulate a failed
        # confirmation. No ID should follow the other across the crossing.
        for i in range(25):
            a, b = 40 + 8*i, 232 - 8*i
            frame = self.frame({"p1": (a, 80), "p2": (b, 80)})
            if abs(a - b) < 40:
                self.index.visible = {}
            boxes = self.tracker.step(frame, i/25)
            if a == b:
                self.assertEqual(boxes, {})
            for pid, box in boxes.items():
                self.assertAlmostEqual(box[0]*320, a if pid == "p1" else b, delta=2)
        self.assertEqual(set(boxes), {"p1", "p2"})
        self.assertGreater(boxes["p1"][0], boxes["p2"][0])

    def test_fresh_model_result_overrides_flow(self):
        frame = self.frame({"p1": (40, 40)})
        self.tracker.step(frame, 0.)
        self.index.visible = {}
        self.assertIn("p1", self.tracker.step(frame, .1))
        self.assertEqual(self.tracker.step(frame, .2), {})
        self.assertEqual(self.tracker.detected, set())
        self.assertEqual(self.tracker.step(frame, .22), {})

    def test_low_texture_and_scene_boundaries(self):
        frame = self.frame({"p1": (10, 20)})
        frame[:] = 100
        self.assertIn("p1", self.tracker.step(frame, 0))
        self.assertFalse(self.tracker.step(frame, .04))
        self.assertIn("p1", self.tracker.step(frame, .08))
        portrait = self.frame({"p2": (50, 180)}, shape=(320, 240))
        self.assertIn("p2", self.tracker.step(portrait, .1))
        self.assertEqual(self.tracker.detected, {"p2"})
        self.index.visible = {}
        fresh = PersonTracker(self.index)
        self.assertEqual(fresh.step(portrait, 0), {})
        self.assertEqual(self.tracker.step(portrait, 0), {})
        self.assertEqual(self.index.calls, [0, .08, .1, 0, 0])

    def test_sudden_displacement_and_texture_change(self):
        for change in ("jump", "replace"):
            with self.subTest(change=change):
                frame = self.frame({"p1": (50, 50)})
                tracker = PersonTracker(self.index)
                tracker.step(frame, .0)
                other = (self.frame({"p1": (192, 104)}) if change == "jump" else
                         self.frame({"p2": (50, 50)}))
                self.index.visible = {}
                self.assertEqual(tracker.step(other, .04), {})
                self.assertEqual(tracker.detected, set())

    def test_scale_and_rotation(self):
        frame = self.frame({"p1": (80, 80)})
        self.tracker.step(frame, .0)
        transform = cv2.getRotationMatrix2D((104, 104), 2, 1.04)
        scaled = cv2.warpAffine(frame, transform, (320, 240))
        box = self.tracker.step(scaled, .04)["p1"]
        self.assertFalse(self.tracker.detected)
        self.assertAlmostEqual(box[2]*320, 48*1.04, delta=.7)

    def test_motion_breaks_ties_only_for_valid_embeddings(self):
        faces = np.array([[100, 30, 40, 40], [10, 30, 40, 40]])
        predicted = {"p1": [.05, .3, .2, .4], "p2": [.5, .3, .2, .4]}
        priors = _overlaps(faces, 200, 100, 2, predicted)
        np.testing.assert_allclose(priors, [[0, 1], [1, 0]])
        known = [_Person(np.array([1, 0])), _Person(np.array([0, 1]))]
        tie = [np.array([.707, .707])] * 2
        self.assertEqual(_assign(known, tie, .43), {})
        self.assertEqual(_assign(known, tie, .43, priors), {0: 1, 1: 0})
        self.assertEqual(_assign(known, tie, .74, priors), {})


if __name__ == "__main__":
    unittest.main()
