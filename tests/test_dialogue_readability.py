"""Low-contrast lips must change locally to count as speaking."""
import unittest

import numpy as np

from algorithms.optimization import dialogue_signal as signal


class DialogueReadability(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(729)
        self.face = np.clip(rng.normal(100, 15, (80, 64)), 16, 220).astype(np.uint8)
        self.face[45:, :] = np.clip(rng.normal(30, 5, (35, 64)), 10, 55)
        self.mouth = (24, 60)

    def test_shadowed_mouth_needs_local_motion_at_detected_position(self):
        face = self.face
        moved = face.copy()
        moved[60:66, 17:31] += 6
        # Previously diluted below the absolute motion floor by the large ROI.
        self.assertEqual(signal._register(face, moved), 0.)
        self.assertGreater(signal._register(face, moved, self.mouth), .5)
        self.assertEqual(signal._register(face, moved, (44, 60)), 0.)

    def test_dark_static_profile_and_exposure_change_do_not_trigger(self):
        face = self.face
        for frame in (face, face + 5, np.roll(face, (1, 1), axis=(0, 1))):
            self.assertLess(signal._register(face, frame, self.mouth), .05)

    def test_flat_patch_and_camera_noise_rejected(self):
        face = self.face
        noisy = face.copy()
        noisy[::2, :] += 8
        self.assertEqual(signal._register(face, noisy, self.mouth), 0.)
        face[45:, :] = 32
        moved = face.copy()
        moved[60:66, 17:31] += 6
        self.assertEqual(signal._register(face, moved, self.mouth), 0.)

    def test_only_a_persistently_weak_track_uses_shadow_motion(self):
        dim=(.1,.2,.2,.4,.7,0.)
        clear=(.1,.2,.2,.4,.8,.6)
        missing=(.1,.2,.2,.4,None,None)
        self.assertEqual(signal._calibrate({"s":[dim]})["s"][0][-1],0.)
        weak=signal._calibrate({"s":[dim]*90+[missing]})
        self.assertEqual(weak["s"][0][-1],.7)
        self.assertIsNone(weak["s"][-1][-1])
        strong=signal._calibrate({"s":[dim]*80,"next":[clear]*20})
        self.assertEqual(strong["s"][0][-1],0.)
        self.assertEqual(strong["next"][0][-1],.6)
