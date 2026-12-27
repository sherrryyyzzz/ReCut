"""SFace backend selection and preprocessing without weights or a video."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from algorithms.detection import faces


class FaceAcceleration(unittest.TestCase):
    def setUp(self):
        recognizer = self.enterContext(patch.object(cv2, "FaceRecognizerSF"))
        self.reference = recognizer.create.return_value
        self.ov = Mock()
        self.enterContext(patch.dict(sys.modules, openvino=self.ov))
        self.compile = self.ov.Core.return_value.compile_model
        self.model = self.compile.return_value
        self.output = np.ones((1, 128), np.float32)
        self.model.return_value = [self.output]

    def test_cpu_uses_opencv_alignment_and_rgb_blob_without_flipping_axes(self):
        encoder = faces._encoder()
        self.assertIsInstance(encoder, faces._CpuEncoder)
        self.assertEqual(self.compile.call_args.args[:2], (str(faces._MODELS / faces._SFACE), "CPU"))
        # Distinct channels and asymmetric landmarks reveal flips, transposes and rescaling.
        crop = np.zeros((112, 224, 3), np.uint8)[:, ::2]
        crop[8, 93], crop[65, 10] = (1, 20, 201), (99, 82, 5)
        self.reference.alignCrop.return_value = crop
        feature = encoder.feature(encoder.alignCrop("frame", "landmarks"))
        self.reference.alignCrop.assert_called_once_with("frame", "landmarks")
        blob, = self.model.call_args.args[0]
        self.assertEqual(blob.dtype, np.float32)
        self.assertTrue(blob.flags.c_contiguous)
        np.testing.assert_array_equal(blob, cv2.dnn.blobFromImage(crop, swapRB=True))
        self.output.fill(0)
        self.assertTrue((feature == 1).all())

    def test_missing_runtime_or_failed_compile_keeps_opencv(self):
        with patch.dict(sys.modules, openvino=None):
            self.assertIs(faces._encoder(), self.reference)
        self.compile.side_effect = RuntimeError("CPU backend unavailable")
        self.assertIs(faces._encoder(), self.reference)

    def test_bad_warmup_keeps_opencv(self):
        for value in (np.ones(127), np.zeros(128), np.full(128, np.nan), np.full(128, np.inf)):
            with self.subTest(size=value.size, first=value[0]):
                self.model.return_value = [value]
                self.assertIs(faces._encoder(), self.reference)
        self.model.side_effect = RuntimeError("warmup failed")
        self.assertIs(faces._encoder(), self.reference)

    def test_mid_scan_failure_cannot_mix_backends_in_one_gallery(self):
        encoder = faces._encoder()
        self.model.side_effect = RuntimeError("inference failed")
        with self.assertRaises(RuntimeError):
            encoder.feature(np.zeros((112, 112, 3), np.uint8))
        self.reference.feature.assert_not_called()

    def test_fallback_preserves_detection_and_similarity_thresholds(self):
        detector = self.enterContext(patch.object(cv2, "FaceDetectorYN"))
        self.enterContext(patch.object(Path, "is_file", return_value=True))
        self.enterContext(patch.object(Path, "mkdir"))
        self.enterContext(patch.object(Path, "write_bytes"))
        with patch.dict(sys.modules, openvino=None):
            index = faces.FaceIndex(faces._ROOT)
        self.assertEqual(detector.create.call_args.args[3], .8)
        detector.create.return_value.detect.return_value = (
            1, np.array([[8, 8, 40, 40, *([0] * 10), .96]], np.float32))
        frame = np.zeros((64, 64, 3), np.uint8)
        for similarity, expected in ((.429, "p2"), (.431, "p1")):
            with self.subTest(similarity=similarity):
                index._known = [faces._Person(np.array([1., 0.]))]
                self.reference.feature.return_value = np.array([similarity, np.sqrt(1-similarity**2)])
                self.assertEqual(index.add(frame, 0), [expected])
                self.assertEqual(index.last_boxes[expected], [.125, .125, .625, .625])
