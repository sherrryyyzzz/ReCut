"""Contact-shot recovery on synthetic frames, without files or model weights."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from algorithms.detection import contact, return_flow


def _sightings(shot, stamps, x=320, pid="target", h=100):
    shot["observed"][pid] = list(stamps)
    shot["tracks"][pid] = [[t, (x-36)/1280, (280-h/2)/720, 72/1280, h/720]
                           for t in stamps]


def _document():
    shots = [dict(id=f"s{i}", start=2.*i, end=2.*i+2, role="main", video="cam",
                  cut="hard" if i else "interval", tracks={}, observed={})
             for i in range(2)]
    shots[0]["incomplete"] = True
    _sightings(shots[0], [0., .4, .8])
    video = dict(id="cam", role="main", duration=4., width=1280, height=720,
                 proxy="proxy/cam.mp4")
    return dict(videos=[video], shots=shots)


def _head(x, score=.9):
    return [score, x, 260, 95, 143]


def _image():
    gray = np.full((360, 640), 90, np.uint8)
    gray[:119] = 210
    return gray


def _capture(stamps, gray):
    # Deliberately report a different nominal rate from the presentation clock.
    pos = iter(stamps)
    props = {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 360,
             cv2.CAP_PROP_FPS: 30}
    cap = Mock()
    cap.isOpened.return_value = True
    cap.get.side_effect = lambda k: next(pos) if k == cv2.CAP_PROP_POS_MSEC else props[k]
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    cap.read.side_effect = [(True, frame)]*len(stamps) + [(False, None)]
    return cap


class Contact(unittest.TestCase):
    def setUp(self):
        self.doc = _document()
        self.shots = self.doc["shots"]
        self.points = list(contact._faces(self.shots, "target"))
        self.image = _image()
        self.ref = contact._profile(self.image, _head(320))

    def test_seed_uses_direct_opening_observations_and_absolute_times(self):
        first, second = self.shots
        _sightings(second, [0., .4, .8], x=910, pid="later")
        _sightings(second, [.35], x=740)
        first["tracks"]["target"].insert(1, [.2, .1, .1, .1, .1])
        seeds = contact._seeds(self.shots)
        self.assertEqual(set(seeds), {"target"})
        self.assertEqual([p[0] for p in seeds["target"]], [0., .4, .8, 2.35])
        self.assertAlmostEqual(seeds["target"][-1][1], 740)
        first["observed"]["target"].remove(.4)
        self.assertFalse(contact._seeds(self.shots))

    def test_ineligible_import_never_opens_proxy(self):
        for reason in ("small", "late", "no cut", "complete", "return_masks", "motion_masks"):
            with self.subTest(reason=reason), patch.object(contact, "_local") as local:
                doc = _document()
                first, second = doc["shots"]
                if reason == "small":
                    _sightings(first, [0., .4, .8], h=36)
                elif reason == "late":
                    _sightings(first, [.4, .8, 1.2])
                elif reason == "no cut":
                    second["cut"] = "interval"
                elif reason == "complete":
                    first.pop("incomplete")
                else:
                    second[reason] = {"existing": [[0., .1, .1, .2, .2]]}
                before = deepcopy(doc)
                contact.prepare(doc, Path("."), Mock())
                local.assert_not_called()
                self.assertEqual(doc, before)

    def _read(self, stamps, image):
        cap = _capture(stamps, image)
        with patch.object(cv2, "VideoCapture", return_value=cap):
            data = contact._read("virtual.mp4", 4., contact._seeds(self.shots), self.shots)
        cap.release.assert_called_once_with()
        return data

    def test_clock_drives_sampling_and_invalid_clocks_are_rejected(self):
        ms = list(range(0, 4000, 50))
        times, _, samples, cuts, _ = self._read(ms, self.image)
        self.assertEqual([times[i] for i in samples], [n/1000 for n in range(0, 4000, 400)])
        self.assertEqual(cuts, [0., 2., 4.])
        for name, invalid in (("nan", [0, float("nan"), *ms[2:]]),
                              ("duplicate", [0, 0, *ms[2:]]),
                              ("reversed", [0, 50, 40, *ms[3:]]),
                              ("jump", [0, *ms[3:]]),
                              ("late start", ms[2:]),
                              ("early EOF", ms[:-4])):
            with self.subTest(name=name):
                self.assertIsNone(self._read(invalid, self.image))

    def test_flat_or_shared_opening_profile_does_not_start_detection(self):
        for shared in (False, True):
            gray = self.image if shared else np.full_like(self.image, 125)
            if shared:
                _sightings(self.shots[0], [0., .4, .8], x=940, pid="second")
            cap = _capture(range(0, 4000, 50), gray)
            before = deepcopy(self.doc)
            with self.subTest(shared=shared), patch.object(cv2, "VideoCapture", return_value=cap), \
                    patch.object(contact, "_local", return_value=(Path("virtual.mp4"),)), \
                    patch.object(contact, "_detect") as detect:
                contact.prepare(self.doc, Path("."), Mock())
                detect.assert_not_called()
                cap.release.assert_called_once_with()
                self.assertEqual(self.doc, before)

    def test_reentry_requires_unique_repeated_moving_evidence(self):
        def anchors(rows):
            return contact._anchors([2., 2.4, 2.8], [self.image]*3, dict(enumerate(rows)),
                                    self.ref, self.points, 2., 4.)

        moving = [_head(x) for x in (330, 420, 510)]
        self.assertTrue(anchors([[q] for q in moving]))
        self.assertFalse(anchors([[q] for q in moving[:2]]))
        self.assertFalse(anchors([[_head(480)]]*3))
        self.assertFalse(anchors([[_head(q[1], .36)] for q in moving]))
        for score in (.9, .89):
            rivals = [[q, _head(q[1]+460, score)] for q in moving]
            self.assertFalse(anchors(rivals))
            self.assertFalse(anchors([row[::-1] for row in rivals]))

    def test_cut_inside_one_editor_shot_does_not_join_masks(self):
        times = [i/20 for i in range(80)]
        raw = {i: [_head(320 if i < 40 else 680+(i-40)*10)] for i in range(0, 80, 8)}
        shot = dict(id="s", start=0., end=4.)
        with patch.object(return_flow, "_step", side_effect=lambda a, b, c, *rest: (c, 25)):
            rows = contact._plan([shot], times, [self.image]*80, raw, self.ref,
                                 self.points, [0., 2., 4.])["s"]
        left, right = rows
        self.assertEqual(left["absent"], [[2., 4.]])
        self.assertEqual(right["absent"], [[0., 2.]])
        self.assertTrue(all(x+w < .5 for _, x, _, w, _ in left["path"]))
        self.assertTrue(all(x+w/2 > .5 for _, x, _, w, _ in right["path"]))

    def test_optical_flow_stops_at_occlusion_and_restarts_from_later_anchor(self):
        texture = np.random.default_rng(8).integers(0, 256, (80, 80), dtype=np.uint8)
        images = [np.zeros_like(self.image) for _ in range(9)]
        for i, frame in enumerate(images):
            if i != 4:
                frame[90:170, 120+2*i:200+2*i] = texture
        times = [i/20 for i in range(9)]
        group = [(0, _head(320)), (8, _head(352))]
        _, _, path = contact._dense(images, times, group, 0., .45)
        self.assertEqual([p[0] for p in path], times[:4] + times[5:])
        for t, x, _, w, _ in path:
            self.assertAlmostEqual((x+w/2)*1280, 320+80*t, delta=1.)
        self.assertGreater(path[3][3], path[0][3])
        self.assertGreater(path[4][3], path[-1][3])

    def test_conflicting_direct_sighting_vetoes_only_its_own_shot(self):
        _sightings(self.shots[1], [.8], x=180)
        before = deepcopy(self.doc)
        cap = _capture(range(0, 4000, 50), self.image)
        raw = {i: [_head(320 if i < 40 else 680+(i-40)*10)] for i in range(0, 80, 8)}
        with patch.object(cv2, "VideoCapture", return_value=cap), \
                patch.object(contact, "_local", return_value=(Path("virtual.mp4"),)), \
                patch.object(contact, "_detect", return_value=raw), \
                patch.object(return_flow, "_step", side_effect=lambda a, b, c, *rest: (c, 25)):
            contact.prepare(self.doc, Path("."), Mock())
        self.assertTrue(self.shots[0].pop("return_masks")["target"])
        self.assertEqual(self.doc, before)

    def test_opening_evidence_must_precede_the_first_physical_cut(self):
        cap = _capture(range(0, 4000, 50), self.image)
        original = cap.read.side_effect
        frames = list(original)
        frames[12:] = [(True, 255-frames[0][1])]*(len(frames)-13) + [(False, None)]
        cap.read.side_effect = frames
        with patch.object(cv2, "VideoCapture", return_value=cap):
            result = contact._read("virtual.mp4", 4., contact._seeds(self.shots), self.shots)
        self.assertIsNone(result)

    def test_inverted_closeup_has_room_for_chin_above_the_center(self):
        x, y, w, h = contact._box(640, 410, 156, 0)
        self.assertLessEqual(y*720, 410-.8*156)
        self.assertGreaterEqual((y+h)*720, 410+.8*156)
        self.assertAlmostEqual(x+w/2, .5)

    def test_weak_matches_can_extend_but_never_redirect_flow(self):
        times = [i/20 for i in range(100)]
        def run(evidence):
            with patch.object(return_flow, "_step", side_effect=lambda a, b, c, *rest: (c, 25)):
                return contact._follow([self.image]*100, times, 0, _head(320), 1, 0., 4., evidence)
        rivals = {i: [(.4, _head(750))] for i in (16, 32)}
        self.assertEqual(run({}).keys(), run(rivals).keys())
        matched = run({i: [(.05, _head(323, .32))] for i in (16, 32)})
        self.assertGreater(max(matched), max(run(rivals)))
        self.assertLess(times[max(matched)], 4.)
        self.assertTrue(all(x == 320 for x, _, _ in matched.values()))

    def test_interval_protection_stops_at_actual_cut(self):
        times = [i/20 for i in range(80)]
        raw = {i: [_head(320)] for i in range(0, 34, 2)}
        self.shots[1].update(cut="interval", end=3.)
        def masks(cuts):
            with patch.object(return_flow, "_step", return_value=None), \
                    patch.object(contact, "_turn", return_value=None):
                return contact._plan(self.shots, times, [self.image]*80, raw,
                                     self.ref, self.points, cuts)
        path = masks([0., 3., 4.])["s1"][0]
        self.assertEqual(path["absent"], [])
        self.assertEqual(path["path"][0][1:], [0., 0., 1., 1.])
        self.assertNotIn("s1", masks([0., 1.8, 3., 4.]))

    def test_dropped_motion_does_not_interpolate_across_a_long_gap(self):
        times = [i/20 for i in range(80)]
        raw = {i: [_head(320)] for i in range(0, 34, 2) if i != 4}
        with patch.object(return_flow, "_step", return_value=None), \
                patch.object(contact, "_turn", return_value=None):
            rows = contact._plan(self.shots, times, [self.image]*80, raw,
                                 self.ref, self.points, [0., 2., 4.])["s0"]
        self.assertTrue(contact._covered(rows, .2, .95, .95))
        self.assertFalse(contact._covered(rows, .4, .95, .95))
