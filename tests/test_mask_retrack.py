"""Real video seeks and optical tracking of manually selected source regions."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from algorithms.detection import mask_retrack


class TestMaskRetrack(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / "cache" / "temp"
        root.mkdir(parents=True, exist_ok=True)
        self.file = Path(self.enterContext(tempfile.TemporaryDirectory(dir=root))) / "clip.avi"
        random = np.random.default_rng(793)
        self.person, self.other = random.integers(10, 246, (2, 48, 48, 3), np.uint8)
        self.updates = []

    def write(self, frames):
        out = cv2.VideoWriter(str(self.file), cv2.VideoWriter_fourcc(*"MJPG"), 25., (320, 240))
        self.assertTrue(out.isOpened())
        try:
            for frame in frames:
                out.write(frame)
        finally:
            out.release()

    @staticmethod
    def box(i):
        return [(32+4*i)/320, (40+i)/240, 48/320, 48/240]

    def frame(self, i, *, subject=True, background=45):
        out = np.full((240, 320, 3), background, np.uint8)
        x, y = 32+4*i, 40+i
        if subject:
            out[y:y+48, x:x+48] = self.person
        # Independent simultaneous motion in the opposite direction.
        u = 240-3*i
        out[145:193, u:u+48] = self.other
        return out

    def run_track(self, box, start=0., end=1., at=0.):
        return mask_retrack.track(self.file, start, end, at, box,
                                  lambda f, msg: self.updates.append((f, msg)))

    def test_seek_at_or_before_and_track_drawn_target_not_distractor(self):
        self.write(self.frame(i) for i in range(45))
        box = self.box(11)
        result = self.run_track(box, start=.20, end=1.40, at=.269)
        # Requested .469 s of the file. The actual visible frame is .44 s.
        self.assertIsNone(result["lost"])
        self.assertEqual(result["start"], .24)
        self.assertEqual(result["path"][0], [.24, *box])
        self.assertEqual(len(result["path"]), 24)
        for i, row in enumerate(result["path"], 11):
            self.assertAlmostEqual(row[0], i/25-.2)
            np.testing.assert_allclose(row[1:], self.box(i), atol=.008)
        fractions = [f for f, msg in self.updates if msg]
        self.assertGreater(len(fractions), 3)
        self.assertEqual(fractions, sorted(fractions))
        self.assertEqual((fractions[0], fractions[-1]), (0., 1.))

    def test_seed_is_exact_and_never_propagates_backward(self):
        self.write(self.frame(i) for i in range(25))
        box = [.399123456, .244234567, .163123456, .20]
        result = self.run_track(box, at=.99999)
        self.assertEqual(result, dict(start=.96, path=[[.96, *box]], lost=None))

    def test_redrawing_on_the_other_subject_reverses_direction(self):
        self.write(self.frame(i) for i in range(25))
        first = self.run_track(self.box(5), at=.20)
        other = self.run_track([225/320, 145/240, 48/320, 48/240], at=.20)
        self.assertIsNone(first["lost"])
        self.assertIsNone(other["lost"])
        self.assertEqual(first["start"], other["start"])
        self.assertAlmostEqual(first["path"][-1][1]*320, 128, delta=2)
        self.assertAlmostEqual(other["path"][-1][1]*320, 168, delta=2)

    def test_variable_timestamps_and_seek_rounding_up(self):
        # The initial nearest-frame seek lands past the request. The fallback
        # seek should recover the exact seed, not round to a nominal FPS tick.
        self.file.touch()
        frame_times = (.0, .041, .122, .215, .247, .309, .39)
        with patch.object(cv2, "VideoCapture") as ctor, patch.object(mask_retrack, "_read") as read:
            cap = ctor.return_value
            cap.get.side_effect = {cv2.CAP_PROP_FPS:25., cv2.CAP_PROP_FRAME_WIDTH:320,
                                   cv2.CAP_PROP_FRAME_HEIGHT:240}.__getitem__
            frames = [(t, self.frame(i)) for i, t in enumerate(frame_times)]
            read.side_effect = [frames[3], *frames]
            result = self.run_track(self.box(2), start=.041, end=.39, at=.158)
            self.assertEqual(cap.set.call_count, 2)
            cap.release.assert_called_once()
        self.assertEqual(result["start"], .081)
        self.assertEqual([r[0] for r in result["path"]], [.081, .174, .206, .268])
        self.assertIsNone(result["lost"])

    def test_scale_estimate_follows_a_growing_object(self):
        def grow(i):
            frame = np.full((240, 320, 3), 40, np.uint8)
            side = 48 + 2*i
            frame[80-i:80-i+side, 100-i:100-i+side] = cv2.resize(self.person, (side, side))
            return frame
        self.write(grow(i) for i in range(13))
        result = self.run_track([100/320, 80/240, 48/320, 48/240], end=.52)
        self.assertIsNone(result["lost"])
        _, x, y, w, h = result["path"][-1]
        self.assertAlmostEqual(w*320, 72, delta=4)
        self.assertAlmostEqual(h*240, 72, delta=4)
        self.assertAlmostEqual((x+w/2)*320, 124, delta=2)
        self.assertAlmostEqual((y+h/2)*240, 104, delta=2)

    def assert_loss(self, result, when, length=1.):
        self.assertEqual(result["lost"], when)
        rows = result["path"]
        self.assertTrue(all(a[0] < b[0] for a,b in zip(rows, rows[1:])))
        self.assertEqual(rows[-3], [round(when-.000001, 6), *rows[-4][1:]])
        self.assertEqual(rows[-2:], [[when, 0., 0., 1., 1.], [length, 0., 0., 1., 1.]])

    def test_loss_never_switches_to_the_replacement_or_reappearing_target(self):
        def occlude(i):
            frame = self.frame(i, subject=not 10 <= i < 15)
            if 10 <= i < 15:
                frame[50:98, 72:120] = self.other
            return frame
        self.write(occlude(i) for i in range(25))
        result = self.run_track(self.box(0))
        self.assert_loss(result, .40)
        self.assertEqual(result["path"][-4][0], .36)

    def test_hard_cut_stops_even_if_the_same_pattern_survives(self):
        self.write(self.frame(i, background=35 if i < 9 else 218) for i in range(25))
        self.assert_loss(self.run_track(self.box(0)), .36)
        # The same cut must have no effect when outside the half-open shot.
        clipped = self.run_track(self.box(0), end=.36)
        self.assertIsNone(clipped["lost"])
        self.assertEqual(clipped["path"][-1][0], .32)

    def test_missing_texture_and_premature_eof_fail_closed(self):
        self.write(np.full((240,320,3), 75, np.uint8) for _ in range(20))
        self.assert_loss(self.run_track(self.box(0)), .04)
        self.write(self.frame(i) for i in range(10))
        self.assert_loss(self.run_track(self.box(0)), .40)

    def test_invalid_coordinates_times_and_row_budget(self):
        self.write(self.frame(i) for i in range(25))
        for invalid in ([0., 0., 0., .1], [0., .7, .5, .4], [-.01, .1, .5, .5],
                        [0., 0., float("nan"), .1], [True, 0., .1, .1], [0, .1]):
            with self.subTest(box=invalid), self.assertRaises(ValueError):
                self.run_track(invalid)
        for start, end, at in ((0., 0., 0.), (0., 1., 1.), (1., 2., -.01), (0., float("inf"), .1)):
            with self.subTest(at=at), self.assertRaises(ValueError):
                self.run_track(self.box(0), start, end, at)
        with patch.object(mask_retrack, "_MAX_ROWS", 5), self.assertRaisesRegex(ValueError, "缩短"):
            self.run_track(self.box(0))
