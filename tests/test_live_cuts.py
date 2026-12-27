"""Small, self-contained cases for real-camera cut detection."""
import unittest

import cv2
import numpy as np

from algorithms.video import engine


def composition(seed):
    """Simulate similar framing, with independent colour and edge details."""
    rng = np.random.default_rng(seed)
    y, x = np.indices((45, 80))
    background = (y < 31) & ((x - 40) ** 2 + (y - 25) ** 2 > 130)
    light = np.where(background, 172, 65)
    texture = rng.integers(-60, 61, (8, 12, 3)).astype(np.float32)
    texture = cv2.resize(texture, (80, 45), interpolation=cv2.INTER_NEAREST)
    texture = np.roll(texture, (seed * 3, seed * 4), axis=(0, 1))
    return (light[..., None] + texture).astype(np.uint8)


class LiveCuts(unittest.TestCase):
    def setUp(self):
        self.frame = composition(1)
        self.reference = engine._signature(self.frame)

    def test_similarly_framed_shots(self):
        for seed in (2, 4):
            with self.subTest(seed=seed):
                other = engine._signature(composition(seed))
                a, b = (cv2.cvtColor(s[0], cv2.COLOR_BGR2GRAY)
                        for s in (self.reference, other))
                self.assertGreater(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED)[0, 0], .75)
                self.assertGreater(float(self.reference[1] @ other[1]), .65)
                self.assertTrue(engine._cut(self.reference, other))
                self.assertTrue(engine._cut(other, self.reference))

    def test_camera_motion_and_exposure(self):
        for dx, dy in ((-13, 0), (12, 4), (0, -7), (-8, -6), (0, 0)):
            moved = cv2.warpAffine(self.frame, np.float32([[1, 0, dx], [0, 1, dy]]),
                                   (80, 45), borderMode=cv2.BORDER_REFLECT)
            for gain, bias in ((1., 0.), (.65, 89.), (.75, 0.)):
                with self.subTest(dx=dx, dy=dy, gain=gain, bias=bias):
                    adjusted = cv2.convertScaleAbs(moved, alpha=gain, beta=bias)
                    self.assertFalse(engine._cut(self.reference, engine._signature(adjusted)))

    def test_local_movement(self):
        for width in (10, 20, 30):
            with self.subTest(width=width):
                frame = self.frame.copy()
                frame[5:40, 25:25 + width] = (35, 25, 105)
                self.assertFalse(engine._cut(self.reference, engine._signature(frame)))

    def test_flat_template_does_not_hide_a_colour_cut(self):
        red = np.full_like(self.frame, (0, 0, 255))
        blue = np.full_like(self.frame, (255, 0, 0))
        self.assertTrue(engine._cut(engine._signature(red), engine._signature(blue)))

    def test_same_central_inset_changes_backdrop(self):
        switched = np.where(self.frame > 127, 0, 255).astype(np.uint8)
        switched[8:-8, 14:-14] = self.frame[8:-8, 14:-14]
        self.assertTrue(engine._cut(self.reference, engine._signature(switched)))


if __name__ == "__main__":
    unittest.main()
