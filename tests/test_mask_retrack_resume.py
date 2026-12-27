"""Verified returns, quiet exits and uncertain gaps in manually selected tracks."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from algorithms.detection.mask_retrack import track
from algorithms.detection.mask_reentry import _Portrait, quiet_edges


class TestMaskReturn(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / "cache" / "temp"
        root.mkdir(parents=True, exist_ok=True)
        self.file = Path(self.enterContext(tempfile.TemporaryDirectory(dir=root))) / "motion.mp4"
        self.person, self.other = np.random.default_rng(793).integers(10,246,(2,48,48,3),np.uint8)
        self.depart = list(range(32,-52,-4)) + [-64]*9
        self.returning = list(range(316,236,-4))
        self.box = [.1, 1/3, .15, 48/180]

    def frame(self, x, tile=None, duplicate=False):
        image = np.full((180,320,3),45,np.uint8)
        tile = self.person if tile is None else tile
        a,b = max(x,0),min(x+48,320)
        if a<b:
            image[60:108, a:b] = tile[:,a-x:b-x]
        # A different, continuously visible candidate must never be picked.
        image[120:168,144:192] = self.person if duplicate else self.other
        return image

    def follow(self, frames):
        writer = cv2.VideoWriter(str(self.file),cv2.VideoWriter_fourcc(*"mp4v"),25.,(320,180))
        self.assertTrue(writer.isOpened())
        try:
            for frame in frames:
                writer.write(frame)
        finally:
            writer.release()
        result = track(self.file,0.,len(frames)/25,0.,self.box,lambda *_:None)
        rows = result["path"]
        self.assertEqual(rows[0],[0.,*self.box])
        self.assertTrue(all(a[0]<b[0] for a,b in zip(rows,rows[1:])))
        for _,x,y,w,h in rows:
            self.assertGreater(min(w,h),0)
            self.assertGreaterEqual(min(x,y),0)
            self.assertLessEqual(max(x+w,y+h),1.000001)
        return result

    def test_left_departure_right_reentry_and_no_sliding_across_picture(self):
        result = self.follow([self.frame(x) for x in self.depart+self.returning])
        self.assertEqual(result["absent"],[[.80,1.20]])
        self.assertEqual(result["resumed"],[1.20])
        self.assertIsNone(result["lost"])
        positions = {row[0]:row[1:] for row in result["path"]}
        self.assertLess(positions[1.199999][0],.05)
        self.assertGreater(positions[1.20][0],.70)
        self.assertFalse(any(r[2:]==[1.,1.] for r in positions.values()))
        self.assertAlmostEqual(result["path"][-1][1]*320,240,delta=2)

    def test_two_cycles_in_one_shot_including_same_edge_return(self):
        route = self.depart + list(range(316,-52,-4)) + [-64]*9 + list(range(-44,60,4))
        result = self.follow([self.frame(x) for x in route])
        self.assertIsNone(result["lost"])
        self.assertEqual(result["absent"],[[.80,1.20],[4.84,5.24]])
        self.assertEqual(result["resumed"],[1.20,5.24])

    def test_reacquisition_after_occlusion_does_not_assert_departure(self):
        route = [32+4*i if i not in range(10,20) else -64 for i in range(36)]
        result = self.follow([self.frame(x) for x in route])
        self.assertFalse(result.get("absent"))
        self.assertEqual(result["resumed"],[.80])
        self.assertIsNone(result["lost"])
        positions = {row[0]:row[1:] for row in result["path"]}
        self.assertNotEqual(positions[.399999],[0.,0.,1.,1.])
        self.assertEqual(positions[.40],[0.,0.,1.,1.])
        self.assertEqual(positions[.799999],[0.,0.,1.,1.])
        self.assertAlmostEqual(positions[.8][0]*320,112,delta=2)

    def test_final_loss_after_an_earlier_return_is_preserved(self):
        route = self.depart+self.returning+[-64]*8
        result = self.follow([self.frame(x) for x in route])
        self.assertEqual(result["absent"],[[.80,1.20]])
        self.assertEqual(result["resumed"],[1.20])
        self.assertEqual(result["lost"],2.)
        self.assertEqual(result["path"][-2:],
                         [[2.,0.,0.,1.,1.],[len(route)/25,0.,0.,1.,1.]])

    def test_distractor_or_tied_candidates_do_not_establish_a_return(self):
        for duplicate in (False, True):
            with self.subTest(duplicate=duplicate):
                frames = [self.frame(x) for x in self.depart]
                frames.extend(self.frame(x, self.person if duplicate else self.other, duplicate)
                              for x in self.returning)
                result = self.follow(frames)
                self.assertFalse(result.get("absent") or result.get("resumed"))
                self.assertIsNotNone(result["lost"])
                self.assertEqual(result["path"][-1][1:],[0.,0.,1.,1.])

    def test_stopping_halfway_out_is_not_an_absence(self):
        route = list(range(32,-28,-4))+[-24]*10+list(range(-24,56,4))
        result = self.follow([self.frame(x) for x in route])
        self.assertFalse(result.get("absent"))
        self.assertTrue(result.get("resumed"))
        self.assertTrue(any(r[1:]==[0.,0.,1.,1.] for r in result["path"]))

    def test_absence_requires_changed_pixels_on_both_sides(self):
        times = [i/25 for i in range(12)]
        windows = np.zeros((12,2,16,16,3),np.uint8)
        windows[:2,0] = 90
        self.assertIsNone(quiet_edges(times,windows))
        windows[9:,1] = 120
        self.assertEqual(quiet_edges(times,windows),[.08,.36])
        windows[5] = 55
        self.assertIsNone(quiet_edges(times,windows))

    def test_model_load_failure_keeps_a_distinct_pattern_trackable(self):
        with patch("algorithms.detection.mask_reentry._Portrait", side_effect=cv2.error("unavailable")):
            result = self.follow([self.frame(x) for x in self.depart+self.returning])
        self.assertEqual(result.get("resumed"),[1.20])

    def test_face_reacquisition_requires_clear_unique_agreement(self):
        frame = self.frame(32)
        rect = np.array([32.,60.,48.,48.])
        other = rect + [100.,0.,0.,0.]
        with patch.object(_Portrait,"_faces",return_value=[rect]) as faces, \
                patch.object(_Portrait,"_vector",return_value=np.array([1.,0.])) as vector, \
                patch.object(cv2.FaceDetectorYN,"create"), patch.object(cv2.FaceRecognizerSF,"create"):
            reference = _Portrait(frame,rect)
            self.assertTrue(reference.valid)
            faces.return_value = [rect,other]
            for scores, accepted in (((.55,.40),False), ((.81,.73),False), ((.31,.85),True)):
                vector.side_effect = [np.array([s,np.sqrt(1-s*s)]) for s in scores]
                result = reference.find(frame)
                if accepted:
                    self.assertAlmostEqual(result[0]*320,132,places=3)
                else:
                    self.assertIsNone(result)
            # Over the per-frame budget, no partial comparison is allowed.
            faces.return_value = [rect]*13
            self.assertIsNone(reference.find(frame))
