"""Protect the original recognition path on cuts and fragmented close-ups."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from algorithms.detection import faces, scene_heads
from algorithms.video import engine


class SceneCuts(unittest.TestCase):
    def continuous(self, values, count=None):
        cap = Mock()
        data = [np.full((48, 80, 3), i, np.uint8) for i in values]
        cap.get.side_effect = lambda k: 20 if k == cv2.CAP_PROP_FPS else count or len(data)
        cap.read.side_effect = [(True, f) for f in data]+[(False, None)]
        cap.grab.return_value = False
        with patch.object(cv2, "VideoCapture", return_value=cap):
            result = engine._continuous_take(Path("fake"))
        cap.release.assert_called_once()
        return result

    def test_encoder_allowed_on_continuous_take_and_brief_occlusion(self):
        self.assertTrue(self.continuous([120]*80))
        self.assertTrue(self.continuous([120]*20+[0]*3+[120]*60))

    def test_encoder_blocked_on_cuts_truncation_and_unclear_ending(self):
        self.assertFalse(self.continuous([100]*20+[0]*50))
        self.assertFalse(self.continuous([100]*20+[0]*20+[100]*40))
        self.assertFalse(self.continuous([100]*20+[0]))
        self.assertFalse(self.continuous([100]*20, 40))

    def test_no_backend_switch_for_multi_source_or_started_gallery(self):
        index = object.__new__(faces.FaceIndex)
        index._encoder = reference = Mock()
        index.single_source, index._known = False, []
        with patch.object(faces, "_encoder") as fast:
            index.accelerate_continuous_take()
            index.single_source, index._known = True, [object()]
            index.accelerate_continuous_take()
            fast.assert_not_called()
            index._known = []
            index.accelerate_continuous_take()
            fast.assert_called_once_with(reference)

    def example(self):
        previous = {"observed": {"p1": [.1, .2, .3, .4]}}
        shot = dict(start=3., end=5., cut="hard", view={"simultaneous": 1}, observed={}, tracks={})
        for i in range(20):
            pid = "p1" if i == 0 else "p2" if i < 10 else "p3"
            shot["observed"].setdefault(pid, []).append(i/10)
            shot["tracks"].setdefault(pid, []).append([i/10, .4, .2+.04*(i % 4), .14, .28])
        return previous, shot

    def test_single_closeup_joins_detections_within_one_shot(self):
        previous, shot = self.example()
        scene_heads._closeup(previous, shot)
        masks = shot["return_masks"]
        self.assertEqual(list(masks), ["p1"])
        row, = masks["p1"]
        self.assertFalse(row["absent"])
        self.assertEqual(row["path"][0][0], 0.)
        self.assertEqual(row["path"][-1][0], 2.)
        self.assertTrue(all(0 <= x and 0 <= y and x+w <= 1 and y+h <= 1
                            for t,x,y,w,h in row["path"]))

    def test_abstain_if_ambiguous_or_no_supported_opening_match(self):
        def missing(shot):
            del shot["observed"]["p2"][3:7]
        for change in (lambda s: s["view"].update(simultaneous=2),
                       lambda s: s["tracks"]["p3"][1].__setitem__(1, .8),
                       lambda s: s["observed"].pop("p1"), missing):
            previous, shot = self.example()
            change(shot)
            scene_heads._closeup(previous, shot)
            self.assertNotIn("return_masks", shot)
        previous, shot = self.example()
        previous["observed"]["p1"].pop()
        scene_heads._closeup(previous, shot)
        self.assertNotIn("return_masks", shot)

