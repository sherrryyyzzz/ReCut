"""Project-scoped checks for pose changes, tiny faces and unsupported IDs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from configs import local
import numpy as np

from algorithms.detection.faces import FaceIndex, _Person, _flow_support, _pose_quality
from algorithms.detection.tracking import PersonTracker


def detection(width=72., head_down=False):
    face = np.array([0., 0., 1., 1., .25, .32, .75, .32, .5, .51,
                     .34, .75, .66, .75, 0.], dtype=np.float32) * width
    if head_down:
        face[8] = .73 * width
        face[11] = face[13] = .60 * width
    face[:2] += 48.
    face[4:14] += 48.
    face[-1] = .81 if head_down else .94
    return face


class _Detector:
    def setInputSize(self, size):
        pass

    def detect(self, frame):
        return (1, self.face[None]) if self.face is not None else (0, None)


class _Encoder:
    def alignCrop(self, frame, face):
        return face

    def feature(self, face):
        return self.vector.copy()


class RealFaceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=local.CACHE / 'temp')
        self.addCleanup(tmp.cleanup)
        self.index = FaceIndex(Path(tmp.name))
        self.detector = self.index._detector = _Detector()
        self.encoder = self.index._encoder = _Encoder()
        self.encoder.vector = np.array([1., 0.])
        self.detector.face = detection()
        self.frame = np.random.default_rng(907).integers(0, 255, (170, 250, 3), np.uint8)

    def test_small_face_remains_visible_until_stronger_sample(self):
        self.detector.face = detection(width=18.)
        self.assertEqual(self.index.add(self.frame, 0), ['p1'])
        self.assertEqual(self.index.weak_ids, {'p1'})
        self.index.weak_ids.clear()
        self.assertEqual(self.index.weak_ids, {'p1'})
        self.detector.face = detection()
        self.assertEqual(self.index.add(self.frame, 1), ['p1'])
        self.assertEqual(self.index.weak_ids, set())

    def test_prefer_frontal_review_thumbnail(self):
        self.assertGreater(_pose_quality(detection()), _pose_quality(detection(head_down=True)))

    def test_continuous_downward_turn_never_updates_identity(self):
        tracker = PersonTracker(self.index)
        tracker.step(self.frame, 0.)
        self.detector.face = detection(head_down=True)
        self.encoder.vector = np.array([.2, .98])
        for i in range(1, 12):
            self.assertEqual(set(tracker.step(self.frame, i/25)), {'p1'})
            self.assertEqual(tracker.detected, set())
        self.assertEqual(len(self.index.people()), 1)
        self.assertEqual(self.index._known[0].samples, 1)
        self.assertEqual(self.index.last_boxes, {})
        self.detector.face = detection()
        self.encoder.vector = np.array([1., 0.])
        for i in range(12, 16):
            tracker.step(self.frame, i/25)
        self.assertEqual(tracker.detected, {'p1'})

    def test_uncertain_flow_cannot_outlive_missing_detection_or_shot(self):
        tracker = PersonTracker(self.index)
        tracker.step(self.frame, 0.)
        self.detector.face = detection(head_down=True)
        self.encoder.vector = np.array([.2, .98])
        for i in range(1, 6):
            tracker.step(self.frame, i/25)
        self.detector.face = None
        for i in range(6, 11):
            boxes = tracker.step(self.frame, i/25)
        self.assertFalse(boxes)
        self.detector.face = detection(head_down=True)
        self.assertEqual(set(PersonTracker(self.index).step(self.frame, 0.)), {'p2'})

    def test_no_indefinite_reseeding(self):
        tracker = PersonTracker(self.index)
        tracker.step(self.frame, 0.)
        self.detector.face = detection(head_down=True)
        self.encoder.vector = np.array([.2, .98])
        for i in range(1, 46):
            boxes = tracker.step(self.frame, i/25)
        self.assertEqual(set(boxes), {'p2'})

    def test_only_same_shot_pose_can_sustain_uncertain_flow(self):
        tracker = PersonTracker(self.index)
        tracker.step(self.frame, 0.)
        self.detector.face = detection(head_down=True)
        self.encoder.vector = np.array([.20, .98])
        for i in range(1, 6):
            tracker.step(self.frame, i/25)
        self.encoder.vector = np.array([.02, 1.])
        for i in range(6, 11):
            boxes = tracker.step(self.frame, i/25)
        self.assertEqual(set(boxes), {'p1'})
        self.assertFalse(tracker.detected)
        self.assertEqual(len(self.index.people()), 1)
        self.assertEqual(set(tracker.step(self.frame, 0.)), {'p2'})

    def test_tiny_blurred_face_does_not_update_gallery(self):
        held = _flow_support([_Person(np.eye(2)[0])], [detection(20)],
                             [np.array([.4, .92])], .43, np.array([[.78]]), {}, {'p1': None})
        self.assertEqual(held, {0: 'p1'})

    def test_rival_clear_face_or_crossing_cannot_reuse_track(self):
        known = [_Person(np.eye(3)[0]), _Person(np.eye(3)[1])]
        def match(vector, priors, face=detection(head_down=True)):
            return _flow_support(known, [face], [np.array(vector)], .43,
                                 np.array([priors]), {}, {'p1': None})
        self.assertFalse(match([.2, .44, .87], [.9, 0.]))
        self.assertFalse(match([.2, .02, .97], [.8, .5]))
        self.assertFalse(match([.2, .02, .97], [.9, 0.], detection()))
        self.assertFalse(match([.01, .02, .99], [.9, 0.]))


if __name__ == '__main__':
    unittest.main()
