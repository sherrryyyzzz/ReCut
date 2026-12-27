"""A leading detector outage is not proof of an empty shot."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from algorithms.optimization import mask_presence, mosaic
from algorithms.video._mosaic_styles import validate_absent


class TestMaskEntrance(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / "cache" / "temp"
        root.mkdir(parents=True,exist_ok=True)
        work = TemporaryDirectory(dir=root)
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.shot = dict(people=["p"], start=1., end=3.)
        self.faces = [[i/10, .035*(i-10), .25, .08, .15] for i in range(10,20)]
        self.raw = dict(tracks={"p":self.faces}, observed={"p":[1.,1.2,1.4]},
                        support={"p":[[1.,None]]})

    def proxy(self, mode="left"):
        file = self.folder / (mode + ".avi")
        writer = cv2.VideoWriter(str(file),cv2.VideoWriter_fourcc(*"MJPG"),25.,(192,144))
        try:
            self.assertTrue(writer.isOpened())
            for i in range(55):
                # A different, earlier shot must not count as movement here.
                image = np.full((144,192,3), 60 if i<25 else 210, np.uint8)
                if i>=45 and mode!="empty":
                    width = 16 if mode=="sudden" else (i-44)*3
                    image[34:60,:width] = 35
                if mode=="moving" and i>=28:
                    image[30:50,80:100] = 25
                if mode=="occupied":
                    image[38:47,:7] = 25
                writer.write(cv2.flip(image,1) if mode=="right" else image)
        finally:
            writer.release()
        return file

    def run_case(self, proxy):
        original = mosaic._follow(self.faces,[],2.,allow_partial=True)[0]
        path = deepcopy(original)
        result = mask_presence.automatic(self.raw,self.shot,"p",path,proxy)
        self.assertEqual(path,original)
        return original,result

    def test_confirmed_entry_precedes_partial_face_and_preserves_track(self):
        for side in ("left","right"):
            with self.subTest(side=side):
                if side=="right":
                    for row in self.faces:
                        row[1] = 1-row[1]-row[3]
                original,(path,gaps,resumed) = self.run_case(self.proxy(side))
                self.assertEqual(gaps,[[0.,.76]])
                self.assertEqual(resumed,[.76])
                self.assertEqual(validate_absent([gaps],1,2.),[[(0.,.76)]])
                self.assertEqual(path[2:],original[2:])
                self.assertFalse(any(row[3:]==[1.,1.] for row in path))
                self.assertEqual(path[0][1:],path[1][1:])
                self.assertAlmostEqual(path[0][1],0 if side=="left" else 1-path[0][3])

    def test_ambiguous_or_missing_images_keep_whole_screen_guard(self):
        for mode in ("empty","moving","sudden","occupied","right","missing"):
            with self.subTest(mode=mode):
                src = self.proxy(mode) if mode!="missing" else self.folder/"missing.avi"
                original,result = self.run_case(src)
                self.assertEqual(result,(original,[],[]))

    def test_missing_timestamp_vetoes_visible_entry(self):
        reader = cv2.VideoCapture(str(self.proxy()),cv2.CAP_FFMPEG)
        self.addCleanup(reader.release)

        class Skipped:
            set = reader.set
            get = reader.get

            def read(self):
                ok,image = reader.read()
                if ok and abs(reader.get(cv2.CAP_PROP_POS_MSEC)-1760)<.01:
                    return reader.read()
                return ok,image

        self.assertIsNone(mask_presence._entry_time(
            Skipped(),25.,1.,self.faces[0],[0.,0.,.17,.15,.29]))

    def test_missing_or_conflicting_tracks_keep_protection(self):
        file = self.proxy()
        for override in (dict(observed={}),dict(observed={"p":[1.2,1.4]}),
                         dict(support={"p":[[0,None]]}),
                         dict(tracks={"p":self.faces,"unknown":[[.24,.2,.1,.2,.2]]})):
            with self.subTest(override=override):
                original = self.raw
                self.raw = {**original,**override}
                path,result = self.run_case(file)
                self.assertEqual(result,(path,[],[]))
                self.raw = original
        for row in self.faces:
            row[1] = 0.
        path,result = self.run_case(file)
        self.assertEqual(result,(path,[],[]))

    def test_held_fragment_must_be_anchored_and_begin_after_empty_prefix(self):
        file = self.proxy()
        track = dict(points=[[1.,0.,.2,.16,.8]],support=[[1.,2.]])
        body = dict(owner="b",path=track)
        self.shot.update(hold_ids={"b":["p"]}, bodies=[body])
        path,result = self.run_case(file)
        self.assertEqual(result,(path,[],[]))
        body["anchor"] = "p"
        self.assertEqual(self.run_case(file)[1][1],[[0.,.76]])
        track["support"] = [[.35,2.]]
        self.assertEqual(self.run_case(file)[1],(path,[],[]))
