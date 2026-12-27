"""Synthetic box metadata tests for optional edge reframing."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from algorithms.detection.faces import FaceIndex
from algorithms.optimization.crop import propose_crop


def example():
    return {"people": ["p1"], "start": 11.5, "end": 13.5, "tracks": {
        "p1": [[n / 2, x, .26, .10, .14] for n, x in enumerate([.03, .05, .07, .09])]
    }}


class CropTests(unittest.TestCase):
    def test_moving_left_edge(self):
        shot = example()
        original = deepcopy(shot)
        crop = propose_crop(shot, ["p1", "notInShot"])
        self.assertEqual(shot, original)
        self.assertEqual(crop["side"], "left")
        size = crop["size"]
        self.assertGreaterEqual(size, 1 / 1.65)
        t, x, y = np.array(crop["points"]).T
        self.assertEqual((t[0], t[-1]), (0, 2))
        self.assertTrue(np.all(np.diff(t) > 0))
        self.assertGreater(x[-1], x[0])
        for axis in (x, y):
            self.assertGreaterEqual(axis.min(), 0.)
            self.assertLessEqual(axis.max() + size, 1.000001)
            self.assertLessEqual(np.max(abs(np.diff(axis)) / np.diff(t)), .13001)
        # Check the protected face at and between the recorded time points.
        fine = np.linspace(0, 2, 81)
        border = np.interp(fine, t, x)
        self.assertTrue(np.all(border > .03 + .04 * fine + .10 + .08))

    def test_mirror_for_portrait_and_landscape(self):
        shot = example()
        shot.update(width=1920, height=1080)
        left = propose_crop(shot, ["p1"])
        shot.update(width=720, height=1280)
        for row in shot["tracks"]["p1"]:
            row[1] = 1 - row[1] - row[3]
        right = propose_crop(shot, ["p1"])
        self.assertEqual(right["side"], "right")
        self.assertEqual(right["size"], left["size"])
        for a, b in zip(left["points"], right["points"]):
            self.assertAlmostEqual(a[1] + b[1] + left["size"], 1.)
            self.assertEqual(a[0], b[0])
            self.assertEqual(a[2], b[2])

    def test_endpoint_has_no_duplicate_knot(self):
        shot = example()
        shot.update(start=11.0, end=12.8)
        shot["tracks"]["p1"].append([1.8, .09, .26, .10, .14])
        points = propose_crop(shot, ["p1"])["points"]
        self.assertEqual([p[0] for p in points], [0., .5, 1., 1.5, 1.8])

    def test_two_people_same_and_opposite_sides(self):
        shot = example()
        shot["people"].append("p2")
        shot["tracks"]["p2"] = [[i / 2, .13, .5, .09, .1] for i in range(4)]
        crop = propose_crop(shot, ["p1", "p2"])
        self.assertTrue(all(x > .3 for _, x, _ in crop["points"]))
        for row in shot["tracks"]["p2"]:
            row[1] = .84
        self.assertIsNone(propose_crop(shot, ["p1", "p2"]))

    def test_protect_other_face_or_decline(self):
        shot = example()
        shot["people"].append("p2")
        shot["tracks"]["p2"] = [[.75, .55, .01, .14, .15]]
        crop = propose_crop(shot, ["p1"])
        for _, x, y in crop["points"]:
            self.assertLessEqual(y, .01)
            self.assertTrue(x < .55 < .69 < x + crop["size"])
        shot["tracks"]["p2"][0][1] = .15
        self.assertIsNone(propose_crop(shot, ["p1"]))

    def test_reject_sparse_tracks_and_unknowns(self):
        a = example()
        track = a["tracks"]["p1"]
        for rows in ([], track[:1], track[:-1], track[1:], track[::2],
                     [track[0], track[2], track[3]], [*track, track[-1]]):
            self.assertIsNone(propose_crop({**a, "tracks": {"p1": rows}}, ["p1"]))
        self.assertIsNone(propose_crop(a, []))
        self.assertIsNone(propose_crop(a, ["nobody"]))
        self.assertIsNone(propose_crop({**a, "exclude": True}, ["p1"]))
        self.assertIsNone(propose_crop({**a, "tracks": {}}, ["p1"]))
        self.assertIsNone(propose_crop({**a, "people": ["p1", "p2"]}, ["p1", "p2"]))

    def test_reject_jump_bad_geometry_and_excessive_zoom(self):
        for j, v in ((0, 55), (1, .22), (2, .49), (3, .2), (3, .0),
                     (1, -.5), (3, float("nan")), (4, float("inf"))):
            shot = example()
            shot["tracks"]["p1"][1][j] = v
            self.assertIsNone(propose_crop(shot, ["p1"]))
        for x in (.21, .45, .68):
            shot = example()
            for row in shot["tracks"]["p1"]:
                row[1] = x
            self.assertIsNone(propose_crop(shot, ["p1"]))

    def test_face_index_boxes_are_clipped_and_cleared(self):
        class Detector:
            def setInputSize(self, size):
                self.size = size

            def detect(self, frame):
                if not frame.any():
                    return 0, None
                face = np.zeros((1, 15), np.float32)
                face[0, :4], face[0, -1] = [-4, 2, 16, 38], .9
                return 1, face

        class Encoder:
            def alignCrop(self, frame, face):
                return frame

            def feature(self, frame):
                return np.array([[1., .0]])

        base = Path(__file__).resolve().parents[1] / "cache" / "temp" / "face"
        base.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=base) as directory:
            index = FaceIndex(Path(directory))
            index._detector, index._encoder = Detector(), Encoder()
            frame = np.ones((20, 100, 3), np.uint8)
            self.assertEqual(index.add(frame, 0.), ["p1"])
            boxes = index.last_boxes
            self.assertEqual(boxes, {"p1": [0., .1, .12, .9]})
            self.assertEqual(index.add(frame * 0, .5), [])
            self.assertEqual(index.last_boxes, {})
            self.assertIn("p1", boxes)


if __name__ == "__main__":
    unittest.main()
