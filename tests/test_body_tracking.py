"""Body detector and feature fixtures, with actual optical flow between frames."""
import unittest

import numpy as np

from algorithms.detection.body_tracking import BodyTracker


class _Models:
    def __init__(self):
        self.boxes, self.features = [], {}
        self.calls = self.samples = 0

    def detect(self, frame):
        self.calls += 1
        return self.boxes

    def embed(self, frame, box):
        self.samples += 1
        return self.features.get(round(box[0]*400))


class BodyTrackingTests(unittest.TestCase):
    def setUp(self):
        self.models = _Models()
        self.tracker = BodyTracker(self.models)
        rng = np.random.default_rng(32)
        self.people = rng.integers(0, 255, (3, 144, 56, 3), np.uint8)

    def frame(self, *people):
        frame = np.full((240, 400, 3), 40, np.uint8)
        self.models.boxes = []
        self.models.features = {}
        for person, x in people:
            frame[40:184, x:x+56] = self.people[person]
            self.models.boxes.append(([x/400, 40/240, 56/400, 144/240], .91-.02*person))
            self.models.features[x] = np.eye(3)[person]
        return frame

    def test_motion_reversing_order_and_sampling(self):
        for i in range(25):
            people = [(0, 30+3*i), (1, 320-2*i)]
            boxes = self.tracker.step(self.frame(*people[::1 if i < 5 else -1]), i / 24)
            self.assertEqual(set(boxes), {"b1", "b2"})
            self.assertEqual(self.tracker.detected, set(boxes) if i % 6 == 0 else set())
            self.assertEqual(set(self.tracker.embeddings), set(boxes) if i % 18 == 0 else set())
            for j, x in people:
                key = f"b{j+1}"
                self.assertAlmostEqual(self.tracker.scores[key], .91-.02*j)
                np.testing.assert_allclose(boxes[key], [x/400, 40/240, 56/400, 144/240], atol=.004)
        self.assertEqual(self.models.calls, 5)
        self.assertEqual(self.models.samples, 4)

    def test_missing_and_reappearing(self):
        tr = self.tracker
        tr.step(self.frame((0, 60)), 0.)
        for t in (.04, .12, .36):
            self.assertFalse(tr.step(self.frame(), t))
            self.assertFalse(tr.scores)
            self.assertFalse(tr.detected)
            self.assertFalse(tr.embeddings)
        self.assertIn("b1", tr.step(self.frame((0, 104)), .50))
        self.assertIn("b2", tr.step(self.frame((0, 104)), 2.))
        self.assertFalse(tr.step(self.frame(), 2.25))
        self.assertIn("b3", tr.step(self.frame((2, 104)), 2.50))

    def test_crossed_tracks_after_occlusion(self):
        tr = self.tracker
        tr.step(self.frame((0, 116), (1, 188)), 0.)
        self.assertFalse(tr.step(self.frame(), .25))
        boxes = tr.step(self.frame((1, 116), (0, 188)), .50)
        self.assertAlmostEqual(boxes["b1"][0], 188 / 400)
        self.assertAlmostEqual(boxes["b2"][0], 116 / 400)
        np.testing.assert_array_equal(tr.embeddings["b1"], [1., 0., 0.])

    def test_ambiguous_crowd_samples_are_not_published(self):
        tr = self.tracker
        boxes = tr.step(self.frame((0, 100), (1, 128)), 0.)
        self.assertEqual(len(boxes), 2)
        self.assertFalse(tr.embeddings)
        self.assertFalse(tr.step(self.frame(), .25))
        # Without clean appearance evidence, neither lost ID may be revived.
        boxes = tr.step(self.frame((0, 115)), .50)
        self.assertEqual(set(boxes), {"b3"})

    def test_crossing_with_similar_clothing_beats_stale_positions(self):
        tr = self.tracker
        frame = self.frame((0, 116), (1, 188))
        self.models.features[188] = [.80, .60, 0.]
        tr.step(frame, 0.)
        tr.step(self.frame(), .25)
        frame = self.frame((1, 116), (0, 188))
        self.models.features[116] = [.80, .60, 0.]
        boxes = tr.step(frame, .50)
        self.assertAlmostEqual(boxes["b1"][0], 188 / 400)
        self.assertAlmostEqual(boxes["b2"][0], 116 / 400)

    def test_texture_on_legs_keeps_an_unpatterned_shirt_moving(self):
        self.people[0, :96] = 150
        tr = self.tracker
        tr.step(self.frame((0, 80)), 0.)
        boxes = tr.step(self.frame((0, 83)), .04)
        self.assertIn("b1", boxes)
        self.assertFalse(tr.detected)
        np.testing.assert_allclose(boxes["b1"], [83/400, 40/240, 56/400, 144/240], atol=.004)

    def test_ambiguous_equal_candidates_do_not_inherit_either_identity(self):
        tr = self.tracker
        tr.step(self.frame((0, 100), (0, 180)), 0.)
        tr.step(self.frame(), .25)
        self.assertEqual(set(tr.step(self.frame((0, 140)), .5)), {"b3"})

    def test_weak_texture_invalid_vector_and_coordinate_bounds(self):
        tr = self.tracker
        frame = self.frame()
        self.models.features[0] = np.full(4, np.nan)
        self.models.boxes = [([-.1, 0, .3, 1.2], .8), ([.4, .4, 0., 1.], .7),
                             ([.2, .4, .3, float('nan')], .9)]
        self.assertEqual(tr.step(frame, .00), {"b1": [0., 0., .2, 1.]})
        self.assertFalse(tr.embeddings)
        self.assertFalse(tr.step(frame, .04))
        self.assertIn("b1", tr.step(frame, .10))
        self.assertIn("b2", tr.step(frame, .00))
        self.assertIn("b3", tr.step(frame[:100], .04))

    def test_entry_and_model_miss_reset_motion(self):
        tr = self.tracker
        tr.step(self.frame((0, 30)), 0.)
        self.assertEqual(set(tr.step(self.frame((0, 30), (1, 160)), .25)), {"b1", "b2"})
        frame = self.frame((0, 30), (1, 160))
        self.models.boxes = self.models.boxes[:1]
        self.assertEqual(set(tr.step(frame, .50)), {"b1"})
        self.assertEqual(set(tr.step(frame, .54)), {"b1"})


if __name__ == "__main__":
    unittest.main()
