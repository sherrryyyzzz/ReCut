"""Offline voice verification tests. No recordings, speech or embeddings are stored."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from algorithms.detection import speaker as sp
from configs.local import ROOT
from tests.test_video import sample, quiet


class Stub:
    def regions(self, pcm):
        return [(0, len(pcm))]

    def embed(self, pcm):
        return np.array([1., 0.], np.float32)


class SpeakerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = TemporaryDirectory(dir=ROOT / "cache" / "temp")
        source = Path(cls.temp.name)
        cls.mute = sample(source / "无声.mp4", [((32, 40, 58), 80)])
        cls.blank = sample(source / "静音轨.mp4", [((32, 40, 58), 80)], silent_track=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_decoding_bounds_and_short_utterance(self):
        pcm = sp._reference(self.blank, .4, 2.4-1e-8)
        self.assertLess(abs(len(pcm) - 2*sp._RATE), 3)
        self.assertEqual(np.max(np.abs(pcm)), 0.)
        with self.assertRaises(ValueError):
            sp._reference(self.blank, 1., 2.9)
        with self.assertRaises(ValueError):
            sp._reference(self.blank, 1., 24.)
        with self.assertRaises(ValueError):
            sp._reference(self.blank, 1., 7.)
        with self.assertRaises(ValueError):
            sp._reference(self.mute, 0., 2.)
        with self.assertRaises(ValueError):
            sp._reference(ROOT.parent / "missing.mp4", 0., 3.)
        with self.assertRaises(ValueError):
            sp._reference(self.blank, 0., float("nan"))

    def test_real_model_silence_and_pooling_short_windows(self):
        model = sp._Models()
        pcm = sp._reference(self.blank, 0, 2.1)
        self.assertEqual(sp._features(pcm).shape, (1, 208, 80))
        with self.assertRaises(ValueError):
            sp._enroll(pcm, model)
        # OpenVINO cannot pool a short input directly. This only verifies
        # the graph on an empty signal, never used for real enrollment.
        for n in (sp._WINDOW, len(pcm)):
            vector = model.embed(pcm[:n])
            self.assertEqual(vector.shape, (192,))
            self.assertAlmostEqual(float(np.linalg.norm(vector)), 1., places=5)
        with patch.object(sp, "_Models", return_value=model):
            report = sp.scan(self.blank, {"a": [(self.blank, 0., 3.)]}, quiet)
        self.assertEqual(report["coverage"], {"a": False})
        self.assertTrue(report["warnings"])
        self.assertFalse(report["events"])

    def test_vad_pauses_and_end_of_clip(self):
        length = sp._FRAME
        scores = [False]*2 + [True]*5 + [False]*3 + [True]*2 + [False]*11 + [True]*6
        result = sp._regions(scores, len(scores)*length-1)
        self.assertEqual(result, [(2*length, 12*length), (23*length, 29*length-1)])
        self.assertEqual(sp._regions([False] * 40, 40*length), [])

    def test_window_start_not_lost_for_short_overhang(self):
        start = 11*sp._RATE
        for extra in (-4000, 0, 1, 500, sp._STEP, 3*sp._STEP+8):
            end = start + sp._WINDOW + extra
            windows = list(sp._windows(start, end))
            self.assertEqual(windows[0][0], start)
            self.assertEqual(windows[0][2], start-sp._PAD)
            self.assertEqual(windows[-1][1], end)
            self.assertEqual(windows[-1][3], end+sp._PAD)
            self.assertTrue(all(a[3] >= b[2] for a,b in zip(windows, windows[1:])))

    def test_neighboring_speaker_and_short_sounds(self):
        pcm = np.zeros(2 * sp._RATE, np.float32)
        known = {"a": np.array([[1., 0.]]), "other": np.array([[0., 1.]])}
        warnings = set()
        hits = list(sp._hits(pcm, 0, Stub(), known, warnings))
        self.assertTrue(hits)
        self.assertTrue(all(e["reliable"] and e["pid"] == "a" for e in hits))
        known["similar"] = np.array([[.98, .199]])
        hits = list(sp._hits(pcm, 0, Stub(), known, warnings))
        self.assertEqual({e["pid"] for e in hits}, {"a", "similar"})
        self.assertFalse(any(e["reliable"] for e in hits))
        self.assertEqual(list(sp._hits(pcm[:3000], 0, Stub(), known, warnings)), [])
        self.assertTrue(warnings)

    def test_combine_overlaps_short_pauses_and_audio_clock(self):
        def item(pid, a, b):
            return dict(pid=pid, start=a, end=b, reliable=True, score=.75)
        merged = sp._combine([item("a", 1.3, 3.), item("b", 3., 4.),
                              item("a", .5, 1.), item("a", 4., 6.)], 5.)
        self.assertEqual([(e["pid"], e["start"], e["end"]) for e in merged],
                         [("a", .5, 3.), ("b", 3., 4.), ("a", 4., 5.)])

    def test_missing_references_and_muted_output(self):
        with patch.object(sp, "_Models") as factory:
            self.assertFalse(sp.scan(self.mute, {"a": []}, quiet)["events"])
            self.assertTrue(sp.scan(self.blank, {"a": []}, quiet)["warnings"])
            self.assertFalse(sp.scan(self.blank, {}, quiet)["events"])
            factory.assert_not_called()

    def test_partial_references_and_aligned_output(self):
        reference = (self.blank, 0., 3.)
        updates = []
        with patch.object(sp, "_Models", return_value=Stub()):
            report = sp.scan(self.blank, {"a": [reference], "b": []},
                             lambda p, m: updates.append(p))
        self.assertEqual(report["coverage"], {"a": True, "b": False})
        self.assertTrue(report["warnings"])
        event, = report["events"]
        self.assertEqual((event["pid"], event["start"]), ("a", 0.))
        self.assertAlmostEqual(event["end"], sp.engine._probe(self.blank).duration)
        self.assertEqual(updates, sorted(updates))
        self.assertEqual(updates[-1], 1.)

    def test_unavailable_models_and_decode_errors_require_review(self):
        refs = {"a": [(self.blank, 0., 3.)]}
        with patch.object(sp, "_Models", side_effect=RuntimeError()):
            report = sp.scan(self.blank, refs, quiet)
        self.assertTrue(report["warnings"])
        self.assertFalse(report["coverage"]["a"])
        with patch.object(sp, "_Models", return_value=Stub()), \
             patch.object(sp, "_blocks", side_effect=ValueError()):
            report = sp.scan(self.blank, refs, quiet)
        self.assertTrue(report["warnings"])
        self.assertFalse(report["events"])


if __name__ == "__main__":
    unittest.main()
