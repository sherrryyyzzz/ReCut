"""Deterministic proxy frames. No media, network or model files required."""

import json
import math
import unittest

import cv2
import numpy as np

from algorithms.optimization.visual_sync import VisualSampler, align_visual, match_window


def frames(seed=0, fps=24, period=None):
    rng = np.random.default_rng(seed)
    points = rng.integers([27, 21, 8], [99, 64, 19], size=(24, 3))
    for i in range(fps * 12):
        t = i / fps
        canvas = np.full((90, 160, 3), (75, 46, 12), dtype=np.uint8)
        if period:
            phase = (t % period) * math.tau / period
            x, y, r = int(80 + 40 * math.cos(phase)), int(45 + 22 * math.sin(phase)), 10
        else:
            k = int(t * 1.6)
            x, y, r = np.round(points[k] + (points[k+1] - points[k]) * (t * 1.6 - k)).astype(int)
        cv2.circle(canvas, (x, y), r, (222, 217, 82), -1)
        yield canvas


def signature(seq, fps=24, t0=0):
    sampler = VisualSampler()
    for i, im in enumerate(seq):
        sampler.add(im, t0 + i / fps)
    return sampler.signature()


def reframe(seq, mirror=False):
    for image in seq:
        region = image[4:82, 8:142]
        if mirror:
            region = region[:, ::-1]
        yield np.clip(region * .86 + [12, 30, 13], 0, 255).astype('uint8')


class VisualSyncTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images = list(frames())
        cls.main = signature(cls.images)

    def assert_match(self, result, expected):
        self.assertIsNotNone(result)
        self.assertTrue(result['reliable'], result)
        self.assertAlmostEqual(result['offset'], expected, delta=.125)
        self.assertEqual(result['method'], 'visual')
        self.assertTrue(0 <= result['score'] <= 100)
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_compact_and_bidirectional(self):
        blob = json.dumps(self.main)
        self.assertLess(len(blob), 3000)  # 12 seconds
        alt = signature(self.images[30:])
        forward = align_visual(json.loads(blob), alt)
        self.assert_match(forward, -1.25)
        self.assert_match(align_visual(alt, self.main), 1.25)
        self.assertEqual((forward['overlap_start'], forward['overlap_end']), (1.25, 12))

    def test_truncated_with_crop_color_shift_and_off_grid_time(self):
        alt = signature(reframe(self.images[29:215]))
        self.assert_match(align_visual(self.main, alt), -29 / 24)

    def test_different_frame_rates(self):
        alt = signature(reframe(list(frames(fps=30))[35:285]), fps=30)
        self.assert_match(align_visual(self.main, alt), -35 / 30)

    def test_shared_motion_with_reversed_view(self):
        alt = signature(reframe(self.images[29:215], mirror=True))
        result = align_visual(self.main, alt)
        self.assert_match(result, -29 / 24)
        self.assertEqual(result['evidence'], 'motion')

    def test_window_uses_absolute_video_times(self):
        main = signature(self.images, t0=5)
        alt = signature(reframe(self.images[90:162]), t0=2)
        result = match_window(main, alt, 8.75, 11.75)
        self.assert_match(result, 2 - 8.75)
        self.assertEqual((result['overlap_start'], result['overlap_end']), (8.75, 11.75))
        self.assertIsNone(match_window(main, alt, 8.75, 9.75))
        self.assertIsNone(match_window(main, alt, 11, 10))
        self.assertIsNone(match_window(main, alt, 20, 24))

    def test_static_and_single_cut(self):
        for seq in ([self.images[0]] * 144, [self.images[0]] * 72 + [self.images[100]] * 72):
            static = signature(seq)
            self.assertIsNone(align_visual(static, static))

    def test_repetition_is_ambiguous(self):
        for period in (1., 3., 5.):
            seq = list(frames(period=period))
            self.assertIsNone(align_visual(signature(seq), signature(seq[24:])))

    def test_unrelated_motion_with_similar_appearance(self):
        for seed in (1, 2, 3):
            self.assertIsNone(align_visual(self.main, signature(frames(seed))))

    def test_unrelated_motion_with_coinciding_scene_cuts(self):
        def edited(seed, color_seed):
            colors = np.random.default_rng(color_seed).integers(0, 110, (12, 3))
            for i, image in enumerate(frames(seed)):
                yield (image // 2 + colors[i // (4 * 24)]).astype('uint8')

        self.assertIsNone(align_visual(signature(edited(0, 43)), signature(edited(32, 86))))

    def test_missing_malformed_short_or_discontinuous(self):
        sampler = VisualSampler()
        for i, image in enumerate(self.images):
            sampler.add(image, i / 24 + (3 if i >= 144 else 0))
        for bad in (None, {}, dict(self.main, data='!'), dict(self.main, t0='nan'),
                    dict(self.main, v=2), signature(self.images[:24]), sampler.signature()):
            self.assertIsNone(align_visual(self.main, bad))
            self.assertIsNone(align_visual(bad, self.main))
