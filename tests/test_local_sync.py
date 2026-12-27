"""Local phase checks use synthetic PCM only. No media files or FFmpeg required."""
import unittest
from unittest.mock import patch

import numpy as np

from algorithms.optimization.multicam import find_windows
from algorithms.video import audio_sync, local_sync


_RATE = local_sync._RATE
_DELAY = .48


def _microphones():
    """A common sound with different gain, reflections and independent noise."""
    rng = np.random.default_rng(386)
    n = 32 * _RATE
    levels = np.repeat(rng.uniform(.02, .32, 320), _RATE // 10)
    source = levels * rng.standard_normal(n)
    main = source + .0025 * rng.standard_normal(n)
    alt = (.5 * source + .12 * np.roll(source, 1) + .075 * np.roll(source, 40)
           + .004 * rng.standard_normal(n))
    alt = np.concatenate([np.zeros(round(_DELAY * _RATE)), alt])
    return main.astype(np.float32), alt.astype(np.float32)


def _signature(pcm):
    data = (np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes()
    return audio_sync._signature_from_db(audio_sync._band_levels(data))


class TestLocalSync(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.main, cls.alt = _microphones()
        cls.clock = dict(score=80, evidence=13, reliable=True, overlap=32, offset=_DELAY,
                         supported_spans=[[0, 10], [12, 32]])

    def test_confirms_expected_offset_in_either_direction_without_retiming(self):
        self.assertTrue(local_sync._supports(self.main, self.alt, 8, 15, _DELAY))
        self.assertTrue(local_sync._supports(self.alt, self.main, 8, 15, -_DELAY))
        for offset in (_DELAY - .05, _DELAY + .05, -_DELAY):
            with self.subTest(offset=offset):
                self.assertFalse(local_sync._supports(self.main, self.alt, 8, 15, offset))

    def test_silence_unrelated_noise_and_incomplete_coverage(self):
        quiet = np.zeros_like(self.main)
        noise = np.random.default_rng(73).standard_normal(len(quiet))
        for a, b in [(quiet, quiet), (self.main, quiet), (quiet, self.main), (self.main, noise)]:
            self.assertFalse(local_sync._supports(a, b, 8, 15, 0))
        self.assertFalse(local_sync._supports(self.alt, self.main, 0, 5, -_DELAY))
        self.assertFalse(local_sync._supports(self.main, self.alt[:-1], 27, 32, _DELAY))

    def test_a_single_common_burst_is_not_sufficient(self):
        size = round(.04 * _RATE)
        burst = np.random.default_rng(93).standard_normal(size)
        # Include a single sound that straddles two whole-second analysis windows.
        for centre in (2.4, 2., 2.5):
            with self.subTest(centre=centre):
                pcm = np.zeros(4 * _RATE, np.float32)
                start = round(centre * _RATE) - size // 2
                pcm[start:start + size] = burst
                self.assertTrue(local_sync._agrees(pcm, pcm, 12.))
                self.assertFalse(local_sync._supports(pcm, pcm, 0, 4, 0))

    def test_two_supported_shots_share_one_decoded_pair(self):
        pair = {"a": self.main, "b": self.alt}
        with patch.object(local_sync, "_decode", side_effect=pair.__getitem__) as decode:
            verify = local_sync.verifier("a", "b", self.clock)
            for start in (7, 8):
                self.assertTrue(verify(dict(start=start, end=15)))
            self.assertEqual(decode.call_count, 2)

    def test_missing_neighbours_weak_clock_or_unsuitable_shot_skip_decoding(self):
        with patch.object(local_sync, "_decode") as decode:
            for spans in ([], [[12, 32]], [[0, 10]], [[0, 8.5], [14.5, 32]],
                          [[0, 2], [12, 32]], [[0, 10], [21, 32]]):
                with self.subTest(spans=spans):
                    clock = dict(self.clock, supported_spans=spans)
                    verify = local_sync.verifier("a", "b", clock)
                    self.assertFalse(verify(dict(start=8, end=15)))
            for update in (dict(score=59), dict(evidence=7), dict(overlap=181)):
                verify = local_sync.verifier("a", "b", dict(self.clock, **update))
                self.assertFalse(verify(dict(start=8, end=15)))
            verify = local_sync.verifier("a", "b", self.clock)
            for end in (10.9, 16.2):
                self.assertFalse(verify(dict(start=8, end=end)))
            decode.assert_not_called()

    def test_failed_decode_is_cached_and_never_confirms_a_shot(self):
        with patch.object(local_sync, "_decode", side_effect=OSError) as decode:
            verify = local_sync.verifier("a", "b", self.clock)
            for start in (7, 8):
                self.assertFalse(verify(dict(start=start, end=15)))
            decode.assert_called_once_with("a")

    def test_multicam_only_fills_a_supported_gap_at_the_original_offset(self):
        # Alternate mic is obscured for two seconds within the middle shot.
        alt = self.alt.copy()
        i = round((10 + _DELAY) * _RATE)
        alt[i:i + 2 * _RATE] = np.random.default_rng(44).normal(0, .14, 2 * _RATE)
        shots = [dict(id=s, video="m", role="main", start=lo, end=hi)
                 for s, lo, hi in (("left", 3, 7), ("middle", 8, 15), ("right", 16, 21))]
        main, other = dict(audio=_signature(self.main)), dict(audio=_signature(alt))

        def match():
            return find_windows(shots, {"m": main}, other, 32 + _DELAY, "alt")

        with patch.object(local_sync, "_decode") as decode:
            windows, _ = match()
            decode.assert_not_called()
        self.assertEqual([w["origin"] for w in windows], ["left", "right"])

        main["audio_proxy"], other["audio_proxy"] = "a", "b"
        pair = {"a": self.main, "b": alt}
        with patch.object(local_sync, "_decode", side_effect=pair.__getitem__):
            windows, report = match()
        self.assertEqual([w["origin"] for w in windows], ["left", "middle", "right"])
        self.assertEqual([w["sync"].get("phase_confirmed", False) for w in windows],
                         [False, True, False])
        self.assertEqual(report[0]["matched"], 3)
        self.assertAlmostEqual(report[0]["offset"], _DELAY)
        self.assertAlmostEqual(windows[1]["start"], 8 + _DELAY)
        self.assertAlmostEqual(windows[1]["end"], 15 + _DELAY)

        # A local phase mismatch must leave the original, confirmed flanks alone.
        pair["b"] = np.roll(alt, round(.06 * _RATE))
        with patch.object(local_sync, "_decode", side_effect=pair.__getitem__):
            windows, report = match()
        self.assertEqual([w["origin"] for w in windows], ["left", "right"])
        self.assertEqual(report[0]["matched"], 2)
