"""Post-render privacy edits using colored frames and a silent audio track."""
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from algorithms.video import engine
from algorithms.video.sanitize import sanitize, _audio_filter, _merge, _plan, _rect
from tests.test_video import sample, quiet


def _stream(path, track):
    command = [*engine._base(), "-loglevel", "error", *engine._input(path),
               "-map", "0:" + track + ":0", "-c", "copy", "-f", "data", "pipe:1"]
    return subprocess.check_output(command, env=engine._child_env(), creationflags=engine._FLAGS)


def _pixels(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    frames = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return np.stack(frames)
            frames.append(frame)
    finally:
        cap.release()


class TestSanitize(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine.TEMP.mkdir(parents=True, exist_ok=True)
        cls.tmp = tempfile.TemporaryDirectory(dir=engine.TEMP)
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.folder = Path(cls.tmp.name)
        white = [((250, 250, 250), 60)]
        cls.no_audio = sample(cls.folder/"无声.mp4", white, fps=30)
        raw = sample(cls.folder/"音轨.mp4", white, fps=30, silent_track=True)
        cls.src = engine.export_video([dict(source=raw, start=0, end=2)],
                                      cls.folder/"本地成片.mp4", quiet)
        cls.text = dict(kind="text", start=.6, end=1.2, box=[.4, .4, .2, .2])
        cls.voice = dict(kind="voice", start=.55, end=.9)

    def test_text_has_spatial_and_temporal_guard_and_preserves_audio(self):
        progress = []
        dest = sanitize(self.src, self.folder/"文字覆盖.mp4", [self.text],
                        lambda f, _:progress.append(f))
        self.assertEqual(progress, sorted(progress))
        self.assertEqual((progress[0], progress[-1]), (0, 1))
        self.assertEqual(_stream(self.src, "a"), _stream(dest, "a"))
        pixels = _pixels(dest)
        self.assertEqual(pixels.shape, (60, 180, 320, 3))
        # [0.6,1.2) plus six frames on each side gives [12,42).
        self.assertGreater(pixels[:12, 90, 160].min(), 230)
        self.assertLess(pixels[12:42, 72:108, 128:192].max(), 20)
        self.assertLess(pixels[12:42, 90, 126].max(), 20)
        self.assertGreater(pixels[42:, 90, 160].min(), 230)
        self.assertGreater(pixels[:, 5, 5].min(), 230)

    def test_voice_only_keeps_encoded_picture_and_audio_duration(self):
        original = self.src.read_bytes()
        dest = sanitize(self.src, self.folder/"声音调整.mp4", [self.voice], quiet)
        self.assertEqual(self.src.read_bytes(), original)
        self.assertEqual(_stream(self.src, "v"), _stream(dest, "v"))
        info = engine._probe(dest)
        self.assertTrue(info.audio)
        self.assertAlmostEqual(info.duration, 2., delta=.01)
        cmd = [*engine._base(), "-loglevel", "error", *engine._input(dest),
               "-map", "0:a:0", "-f", "s16le", "pipe:1"]
        pcm = subprocess.check_output(cmd, env=engine._child_env(), creationflags=engine._FLAGS)
        self.assertLess(abs(len(pcm)//4 - 96000), 1024)  # AAC tail padding
        self.assertFalse(any(pcm))

    def test_overlaps_fades_and_boundaries_on_sample_clock(self):
        events = [dict(kind="voice", start=a, end=b) for a,b in
                  [(1.7, 2.), (.3, .65), (.01, .1), (.2, .4), (.5, .65)]]
        spans, masks = _plan(events, engine._probe(self.src), 60)
        self.assertFalse(masks)
        self.assertEqual(spans, [(0,36960), (75840,96000)])
        self.assertEqual(_merge([(20,30),(4,18),(12,19)], 1), [(4,30)])
        af = _audio_filter(spans, 60)
        self.assertIn("val(ch)", af)
        self.assertIn("max(0-n,n-36960)/384", af)
        self.assertIn("atrim=end_sample=96000", af)

    def test_overlapping_masks_without_sound_do_not_add_a_track(self):
        events = [self.text, dict(kind="text", start=.9, end=2., box=[.9,.9,.1,.1])]
        out = sanitize(self.no_audio, self.folder/"静画面.mp4", events, quiet)
        self.assertFalse(engine._probe(out).audio)
        pixels = _pixels(out)
        self.assertLess(pixels[30, -3, -3].max(), 20)
        self.assertLess(pixels[30, 90, 160].max(), 20)
        self.assertGreater(pixels[-1, 90, 160].min(), 230)
        self.assertLess(pixels[-1, -3, -3].max(), 20)
        self.assertEqual(_rect([0,0,1,1], 320,180), (0,0,320,180))

    def test_large_mixed_job_keeps_commands_short(self):
        events = [self.voice] + [
            dict(kind="text", start=.4, end=1.5,
                 box=[(i%24)*.04, (i//24)*.04, .02, .02]) for i in range(576)
        ]
        with patch.object(engine, "_run", wraps=engine._run) as run:
            out = sanitize(self.src, self.folder/"混合保护.mp4", events, quiet)
            args = run.call_args.args[0]
            self.assertLess(len(subprocess.list2cmdline(args)), 3000)
        self.assertTrue(engine._probe(out).audio)
        frames = _pixels(out)
        self.assertEqual(len(frames), 60)
        self.assertGreater(frames[1,1,1].min(), 230)
        self.assertLess(frames[24,1,1].max(), 20)
        self.assertLess(frames[24,166,296].max(), 20)
        self.assertGreater(frames[-1,1,1].min(), 230)

    def test_reject_invalid_edits_and_existing_targets(self):
        dest = self.folder/"invalid.mp4"
        for edits in ([], [dict(self.text, box=[.5,.5,1,1])], [dict(self.text, box=None)],
                      [dict(self.voice, end=float("inf"))], [dict(self.voice, start=-1)],
                      [dict(self.voice, start=2, end=3)], [dict(kind="face", start=0, end=1)]):
            with self.assertRaises(ValueError):
                sanitize(self.src, dest, edits, quiet)
        with self.assertRaises(ValueError):
            sanitize(self.no_audio, dest, [self.voice], quiet)
        self.assertFalse(dest.exists())
        for existing in (self.src, self.no_audio):
            with self.assertRaises(ValueError):
                sanitize(self.src, existing, [self.text], quiet)

    def test_failure_does_not_leave_partial_file(self):
        dest = self.folder/"failure.mp4"
        scratch = []
        def fail(args, *_):
            partial = Path(args[-1])
            partial.write_bytes(b"partial")
            scratch.append(partial.parent)
            raise RuntimeError("test")
        with patch.object(engine,"_run",side_effect=fail), self.assertRaises(RuntimeError):
            sanitize(self.src, dest, [self.voice, self.text], quiet)
        self.assertFalse(dest.exists())
        self.assertFalse(scratch[0].exists())


if __name__ == "__main__":
    unittest.main()
