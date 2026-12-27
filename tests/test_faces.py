"""Local tests. No user photographs, network access or external fixtures required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from algorithms.detection.faces import FaceIndex, _assign, _Person


class FaceGroupingTests(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parents[1] / "cache" / "temp" / "face"
        base.mkdir(parents=True, exist_ok=True)
        tmp = TemporaryDirectory(dir=base)
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name)
        self.index = FaceIndex(self.project)

    def test_real_models_and_empty_frame(self):
        for shape in ((360, 640, 3), (512, 283, 3), (17, 19, 3)):
            frame = np.zeros(shape, np.uint8)
            self.assertEqual(self.index.add(frame, 0.0), [])
        self.assertEqual(self.index.people(), [])
        # Exercise the real SFace network even without a portrait fixture.
        feat = self.index._encoder.feature(np.full((112, 112, 3), 60, np.uint8))
        self.assertEqual(feat.size, 128)
        self.assertTrue(np.isfinite(feat).all())
        self.assertGreater(float(np.linalg.norm(feat)), 0.)

    def test_invalid_detector_geometry_is_dropped(self):
        class Invalid:
            def setInputSize(self, size): pass
            def detect(self, frame):
                boxes=np.ones((3,15),np.float32)
                boxes[0,2]=np.inf
                boxes[1,5]=np.nan
                boxes[2,3]=1e20
                return 3,boxes
        self.index._detector=Invalid()
        self.assertEqual(self.index.add(np.zeros((64,64,3),np.uint8),0),[])
        self.assertEqual(self.index.people(),[])

    def test_grouping_and_thumbnails(self):
        class TestDetector:
            def setInputSize(self, size):
                self.size = size

            def detect(self, frame):
                # The two boxes are in reverse order after a source change.
                boxes = np.zeros((2, 15), np.float32)
                boxes[:, :4] = [[0, 5, 45, 55], [95, 10, 40, 54]]
                boxes[:, -1] = .95
                return 2, boxes if frame[0, 0, 0] == 0 else boxes[::-1]

        class TestEncoder:
            def alignCrop(self, frame, face):
                return face[0]

            def feature(self, x):
                return np.array([x == 0, x != 0], np.float32)

        self.index._detector = TestDetector()
        self.index._encoder = TestEncoder()
        frame = np.zeros((84, 140, 3), np.uint8)
        self.assertEqual(self.index.add(frame, 4.2), ["p1", "p2"])
        self.assertEqual(self.index.add(255 - frame, .0), ["p2", "p1"])
        people = self.index.people()
        self.assertEqual([p["id"] for p in people], ["p1", "p2"])
        for person in people:
            raw = np.frombuffer((self.project / person["thumb"]).read_bytes(), np.uint8)
            self.assertEqual(cv2.imdecode(raw, cv2.IMREAD_COLOR).shape, (160, 160, 3))

    def test_one_to_one(self):
        known = [_Person(np.array([1, 0]))]
        a, b = np.array([.8, .6]), np.array([1., 0.])
        self.assertEqual(_assign(known, [a, b], .43), {1: 0})
        self.assertEqual(_assign(known, [-b], .43), {})

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            self.index.add(np.zeros((2, 3), np.uint8), .0)


if __name__ == "__main__":
    unittest.main()
