"""Numerical band-level fixtures only. The media fixture contains silence."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from algorithms.video import audio_sync as sync, engine
from algorithms.optimization.multicam import find_windows
from tests.test_video import sample


def _levels(frames, seed):
    """Synthetic measurements, in dB per band. No waveform is constructed."""
    rng = np.random.default_rng(seed)
    levels = rng.normal(0, 6, (frames + 2, sync._BANDS))
    levels += rng.normal(0, 7, (frames + 2, 1))
    return -42 + (levels[:-2] + 2 * levels[1:-1] + levels[2:]) / 4


def _sig(levels):
    return json.loads(json.dumps(sync._signature_from_db(levels)))


class TestAudioSync(unittest.TestCase):
    def test_shared_intro_does_not_label_a_silent_remainder(self):
        levels = np.full((600, sync._BANDS), -80.)
        levels[:160] = _levels(160, 77)
        signal = {"audio": _sig(levels)}
        shots = [dict(video="a", role="main", id=str(i), start=i*3, end=i*3+3)
                 for i in range(8)]
        windows, report = find_windows(shots, {"a":signal}, signal, 24, "b")
        self.assertEqual(report[0]["method"], "audio")
        self.assertEqual([w["origin"] for w in windows], ["0", "1"])

    def test_evidence_spans_use_the_main_clock_with_silent_gap(self):
        levels = np.full((600, sync._BANDS), -80.)
        levels[:160] = _levels(160, 77)
        levels[-160:] = _levels(160, 29)
        main = np.concatenate([_levels(50, 11), levels])
        result = sync.align_audio(_sig(main), _sig(levels))
        self.assertTrue(result["reliable"], result)
        self.assertEqual(result["supported_spans"], [[2., 8.4], [19.6, 26.]])

    def test_shift_order_noise_eq_and_round_trip(self):
        a = _levels(430, 37)
        rng = np.random.default_rng(116)
        shifted = 0.83 * a + np.linspace(-13, 1, sync._BANDS)
        shifted += rng.normal(0, 1.6, shifted.shape)
        b = np.concatenate((_levels(83, 17), shifted, _levels(29, 41)))
        first, second = _sig(a), _sig(b)
        self.assertLess(len(first["data"]), 15 * len(a))
        for main, alt, offset in ((first, second, 3.32), (second, first, -3.32)):
            result = json.loads(json.dumps(sync.align_audio(main, alt)))
            self.assertTrue(result["reliable"], result)
            self.assertAlmostEqual(result["offset"], offset, delta=0.021)
            self.assertGreaterEqual(result["evidence"], 3)
            self.assertEqual(result["overlap"], 17.2)
            self.assertGreaterEqual(result["score"], 70)
            self.assertLessEqual(result["score"], 100)

    def test_partial_overlap_and_fractional_hop(self):
        data = _levels(1650, 9)
        # Only 6 seconds overlap, near opposite ends of long recordings.
        a = data[:900]
        b = data[750:]
        result = sync.align_audio(_sig(a), _sig(b))
        self.assertTrue(result["reliable"], result)
        self.assertAlmostEqual(result["offset"], -30, delta=0.02)
        self.assertEqual(result["overlap"], 6)
        # Camera B starts 53.35 feature steps after A.
        b = 0.65 * a[53:-1] + 0.35 * a[54:]
        result = sync.align_audio(_sig(a), _sig(b))
        self.assertTrue(result["reliable"], result)
        self.assertAlmostEqual(result["offset"], -53.35 / sync._HZ, delta=0.012)

    def test_below_required_overlap_does_not_snap_to_the_boundary(self):
        data = _levels(145, 12)
        a = _sig(data[:125])
        exact = sync.align_audio(a, _sig(data[5:130]))
        self.assertTrue(exact["reliable"], exact)
        # 119 shared frames. A neighboring lag has 120 and is correlated too.
        short = sync.align_audio(a, _sig(data[6:131]))
        self.assertFalse(short["reliable"], short)

    def test_periodicity_repeated_excerpt_and_conflicting_offsets(self):
        a = _levels(560, 7)
        cyclic = np.tile(_levels(35, 18), (16, 1))
        for main, alt in [
            (cyclic, cyclic),
            (a, np.concatenate([a, _levels(106, 12), a])),
            (a, np.concatenate([a[:280], _levels(50, 19), a[280:]])),
        ]:
            result = sync.align_audio(_sig(main), _sig(alt))
            self.assertFalse(result["reliable"], result)
            self.assertTrue(result["reason"])

    def test_unrelated_and_brief_common_event(self):
        a, b = _levels(750, 12), _levels(750, 30)
        self.assertFalse(sync.align_audio(_sig(a), _sig(b))["reliable"])
        # A shared loud event can dominate the total energy but cannot
        # corroborate an offset across three independent windows.
        a = -55 + (a + 42) * 0.17
        b = -55 + (b + 42) * 0.17
        a[280:320] = b[280:320] = _levels(40, 99)
        result = sync.align_audio(_sig(a), _sig(b))
        self.assertFalse(result["reliable"], result)
        self.assertLess(result["evidence"], 3)

    def test_insufficient_silent_stationary_and_invalid(self):
        self.assertIsNone(_sig(_levels(100, 5)))
        self.assertIsNone(_sig(np.full((300, sync._BANDS), -80)))
        self.assertIsNone(_sig(np.full((300, sync._BANDS), -22)))
        sig = _sig(_levels(300, 15))
        for missing in (None, {}, {**sig, "frames": 200}, {**sig, "data": "!!"},
                        {**sig, "hz": 100}, {**sig, "frames": 10**12}):
            self.assertIsNone(sync.align_audio(sig, missing))

    def test_silence_and_missing_track_leave_no_pcm_on_disk(self):
        engine.TEMP.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=engine.TEMP) as d:
            folder = Path(d)
            for silent_track in (True, False):
                src = sample(folder / "空白.mp4", [((0, 0, 0), 105)], size=(80, 64),
                             fps=10, silent_track=silent_track)
                self.assertIsNone(sync.audio_signature(src))
                self.assertEqual(list(folder.iterdir()), [src])
        with self.assertRaises(ValueError):
            sync.audio_signature(engine.ROOT.parent / "outside.mp4")
