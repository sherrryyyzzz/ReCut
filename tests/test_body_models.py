"""Offline tests for the actual local OpenVINO graphs and coordinate handling."""
import unittest

import numpy as np

from algorithms.detection.body_models import BodyModels, _decode, _letterbox
from models.body.fetch_models import FILES, FOLDER, verified


class BodyModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = BodyModels()

    def test_offline_manifest_and_graph_inference(self):
        for name, digest in FILES.items():
            self.assertTrue(verified(FOLDER / name, digest), name)
        self.assertEqual(self.models.detect(np.zeros((360, 640, 3), np.uint8)), [])
        image = np.random.default_rng(101).integers(0, 256, size=(172, 86, 3), dtype=np.uint8)
        before = image.copy()
        vector = self.models.embed(image, [0, 0, 1, 1])
        self.assertEqual(vector.shape, (256,))
        self.assertAlmostEqual(np.linalg.norm(vector), 1., places=5)
        # The next inference must not mutate the previous result or the input.
        snapshot = vector.copy()
        other = self.models.embed(image, [.1, .2, .6, .7])
        self.assertFalse(np.shares_memory(vector, other))
        np.testing.assert_array_equal(snapshot, vector)
        np.testing.assert_array_equal(image, before)

    def test_letterbox_and_normalized_coords_in_both_orientations(self):
        for h, w in ((640, 359), (241, 640), (321, 543)):
            image = np.full((h, w, 3), [10, 70, 200], np.uint8)
            tensor, area = _letterbox(image)
            self.assertEqual(tensor.shape, (1, 3, 320, 544))
            np.testing.assert_array_equal(tensor[0, :, 160, 272], [10., 70., 200.])
            left, top, width, height = area
            row = [0., 1., .88, (left+width*.1)/544, (top+height*.2)/320,
                   (left+width*.9)/544, (top+height*.94)/320]
            det = _decode(np.array(row, np.float32), area, .5)
            self.assertEqual(len(det), 1)
            np.testing.assert_allclose(det[0][0], [.1, .2, .8, .74], atol=1e-6)

    def test_clipping_padding_and_invalid_proposals(self):
        rows = np.array([[0, 1, .92, .37, -.05, .69, 1.02],
                         [0, 1, .98, 0, 0, .15, 1],  # in border padding
                         [0, 1, .95, .6, .2, .4, .8],
                         [0, 3, .99, .4, .2, .6, .8],
                         [0, 1, .32, .4, .2, .6, .8],
                         [0, 1, .90, .4, .2, np.nan, .8],
                         [-1, 1, .9, .4, .1, .7, .7]])
        det = _decode(rows, (192, 0, 160, 320), .5)
        self.assertEqual(len(det), 1)
        (x, y, w, h), score = det[0]
        self.assertEqual((y, h, score), (0., 1., .92))
        self.assertAlmostEqual(x+w, 1.)

    def test_abstain_on_bad_crop_and_empty_image(self):
        image = np.random.default_rng(61).integers(0, 256, size=(160, 80, 3), dtype=np.uint8)
        for box in ([0, 0, np.nan, .7], [1.2, 0, 1, 1], [0, 0, 1, .1],
                    [-.8, 0, .5, .5], [0, 0, -.1, 1], [1, 2], [0, 0, .05, 1]):
            self.assertIsNone(self.models.embed(image, box))
        self.assertIsNone(self.models.embed(np.zeros_like(image), [0, 0, 1, 1]))
        with self.assertRaises(ValueError):
            self.models.detect(np.zeros((100, 100), np.uint8))
        with self.assertRaises(ValueError):
            self.models.embed(np.zeros((0, 100, 3), np.uint8), [0, 0, 1, 1])
