"""Audiovisual evidence cannot be reproduced by a lighting change or a single shrug."""
import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from algorithms.optimization import dialogue_signal as signal


def _clip():
    samples = [[n/10, .25, .35, .15, .29] for n in range(16)]
    observations = [s[0] for s in samples[::2]]
    shot = dict(id="side", role="alt", paired="main", start=8., end=9.6, video="other",
                view=dict(cuts=0, simultaneous=1), tracks={"face":samples}, observed={"face":observations})
    main = dict(id="main", start=2., end=3.6, video="source", role="main")
    videos = [dict(id="source", role="main", audio=True, duration=4., proxy="proxy/source.mp4"),
              dict(id="other", role="alt", audio=False, duration=10., proxy="proxy/side.mp4")]
    return dict(shots=[main,shot], videos=videos)


def _rows(strength, height=None):
    return [(i/10., .4, .35 if height is None else height[i], .25, strength) for i in range(16)]


class DialogueSignal(unittest.TestCase):
    def test_sparse_mouth_landmarks_capture_profile_and_reject_extra_face(self):
        frame = np.zeros((160,160,3), np.uint8)
        net = Mock()
        box = [.19,.19,.625,.625]
        landmarks = np.float32([30,30,100,100, 50,66,54,66,34,80, 46,98,54,104,.9])
        for bad in (None, [landmarks, landmarks], [landmarks*np.nan]):
            net.detect.return_value = None, bad
            self.assertIsNone(signal._mouth(net,frame,box))
        net.detect.return_value = None, [landmarks]
        center = signal._mouth(net,frame,box)
        self.assertEqual(center, (13,57))
        face = np.clip(np.random.default_rng(92).normal(120,24,(80,64)),0,255).astype(np.uint8)
        moved = face.copy()
        moved[54:63,3:15] //= 2
        self.assertGreater(signal._register(face,moved,center), .7)
        self.assertLess(signal._register(face,moved), .1)

    def test_upper_face_registration_rejects_motion_and_lighting(self):
        face = np.clip(np.random.default_rng(208).normal(120, 24, (80,64)), 10, 245).astype(np.uint8)
        moved = np.roll(face, (1,2), axis=(0,1))
        for b in (face, moved, face+7):
            self.assertLess(signal._register(face,b), .05)
        moved[57:68,22:46] //= 2
        self.assertGreater(signal._register(face,moved), .75)
        self.assertIsNone(signal._register(face, np.zeros_like(face)))

    def test_lip_movement_requires_concurrent_voice(self):
        lips = _rows(.8)
        self.assertEqual(signal._summarize(lips, 1., 1.6, bytes(200))["speech"], 0.)
        track = bytes([1]*100 + [0]*100)
        self.assertGreater(signal._summarize(lips, 0., 1.6, track)["speech"], .95)
        self.assertEqual(signal._summarize(_rows(0.), 0., 1.6, track)["speech"], 0.)
        isolated = _rows(0.)
        isolated[4] = lips[4]
        self.assertLess(signal._summarize(isolated, 0., 1.6, track)["speech"], .1)

    def test_listener_nod_and_lift_reject_jitter_and_large_pan(self):
        track = bytes([1]*100)
        def evidence(y):
            return signal._summarize(_rows(0., y), 0., 1.6, track)
        still = np.full(16,.35)
        self.assertEqual(evidence(still)["reaction"], 0.)
        for move in (np.sin(np.arange(16)*.65)*.022, np.linspace(.06,-.04,16)):
            score = evidence(still + move)
            self.assertGreater(score["reaction"], .43)
            self.assertEqual(score["speech"], 0.)
        jitter = still.copy()
        jitter[6] = .41
        self.assertEqual(evidence(jitter)["reaction"], 0.)
        self.assertEqual(evidence(np.linspace(.1,.9,16))["reaction"], 0.)

    def test_observations_require_usable_direct_single_portrait(self):
        shot = _clip()["shots"][1]
        self.assertEqual(len(signal._observations(shot)), 16)
        for change in (dict(view=dict(simultaneous=2, cuts=0)),
                       dict(view=dict(simultaneous=1, cuts=1)), dict(observed={}),
                       dict(distant_group=True), dict(tracks={"face":[[i/10,.28,.27,.055,.09] for i in range(16)]}),
                       dict(tracks={"face":[[i/10,.28,.48,.36,.52] for i in range(16)]})):
            with self.subTest(change=change):
                self.assertEqual(signal._observations({**shot, **change}), ())

    def test_use_original_face_not_body_and_map_to_main_clock(self):
        doc = _clip()
        original = deepcopy(doc)
        working = deepcopy(doc["shots"])
        working[1]["tracks"] = {"person":[[0.,0.,0.,1.,1.]]}
        with (patch.object(signal, "_voice_track", return_value=bytes([0]*100+[1]*40+[0]*60)),
              patch.object(signal, "_local", return_value=(Path("side.mp4"),)),
              patch.object(signal, "_scan", return_value={"side":_rows(.8)}) as scan):
            cues = signal.extract(doc, working, Path("."))
        self.assertEqual(doc, original)
        self.assertEqual(len(scan.call_args.args[1][0][2]), 16)
        self.assertEqual(set(cues), {"side"})
        one,two = cues["side"]["windows"]
        self.assertEqual((one["start"], one["end"], two["end"]), (0., .8, 1.6))
        self.assertEqual((one["voice"],two["voice"]), (1.,0.))
        self.assertGreater(one["speech"], .9)
        self.assertEqual(two["speech"], 0.)
        json.dumps(cues, allow_nan=False)

    def test_no_audio_no_local_file_or_unpaired_returns_no_evidence(self):
        doc = _clip()
        with patch.object(signal, "_scan") as scan:
            for track in (None, bytes(200), bytes([1]*200)):
                with patch.object(signal, "_voice_track", return_value=track):
                    self.assertEqual(signal.extract(doc,doc["shots"],Path(".")), {})
            doc["shots"][1].pop("paired")
            with (patch.object(signal, "_voice_track", return_value=bytes([1]*200)),
                  patch.object(signal, "_local", return_value=(Path("side.mp4"),))):
                self.assertEqual(signal.extract(doc,doc["shots"],Path(".")), {})
            scan.assert_not_called()

    def test_bad_decoder_falls_back_without_replacing_the_original_plan(self):
        doc = _clip()
        with (patch.object(signal, "_voice_track", return_value=bytes([1]*200)),
              patch.object(signal, "_local", return_value=(Path("side.mp4"),)),
              patch.object(signal, "_scan", side_effect=OSError("unavailable"))):
            self.assertEqual(signal.extract(doc, doc["shots"], Path(".")), {})
