"""Frame and sample checks for ReCut's edit decision list. Inputs are synthetic."""
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from algorithms.video import engine
from tests.test_video import colors, quiet, sample


def _gradient(path):
    """A stationary coordinate chart surrounded by black frames, no audio."""
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    frame[:, :, 0] = np.rint(np.linspace(0, 255, 320))
    frame[:, :, 2] = np.rint(np.linspace(0, 255, 180))[:, None]
    black = bytes(frame.nbytes)
    cmd = [*engine._base(), "-loglevel", "error", "-f", "rawvideo", "-s", "320x180",
           "-r", "30", "-pix_fmt", "rgb24", "-i", "pipe:0", *engine._H264, str(path)]
    subprocess.run(cmd, input=black * 15 + frame.tobytes() * 30 + black * 15,
                   check=True, env=engine._child_env(), creationflags=engine._FLAGS)
    return path


def _read_centers(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    values = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return np.array(values)
            values.append(frame[87:93, 157:163, ::-1].mean(axis=(0, 1)))
    finally:
        cap.release()


class TestRender(unittest.TestCase):
    def setUp(self):
        engine.TEMP.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=engine.TEMP)
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.output = self.folder / "edit.mp4"

    def test_crop_uses_source_time_before_retiming(self):
        src = _gradient(self.folder / "coordinates.mp4")
        for keys in (3, 101):  # Short command and filter file paths.
            pts = []
            for t in np.linspace(0, 1, keys):
                x = 0.6 * (1 - abs(2 * t - 1))
                pts.append([t, x, 0.6 - x])
            clip = dict(source=src, start=0.5, end=1.5, duration=2.0,
                        crop=dict(size=0.4, points=pts))
            engine.export_video([clip], self.output, quiet)
            pixels = _read_centers(self.output)
            self.assertEqual(len(pixels), 60)
            # R and B directly encode the source x and y positions.
            self.assertGreater(pixels.sum(axis=1).min(), 220)
            expected = [[51, 204], [128, 128], [204, 51], [128, 128], [51, 204]]
            actual = pixels[[0, 14, 30, 44, 59]][:, [0, 2]]
            np.testing.assert_allclose(actual, expected, atol=17)

    def test_slow_and_fast_never_include_neighbors(self):
        src = sample(self.folder / "stripes.mp4", [((0, 255, 0), 15),
                     ((255, 0, 0), 15), ((0, 0, 255), 15), ((0, 255, 0), 15)], fps=30)
        clips = [dict(source=src, start=0.5, end=1.5, duration=d) for d in (2.0, 0.4)]
        engine.export_video(clips, self.output, quiet)
        frames = list(colors(self.output))
        self.assertEqual(len(frames), 72)
        self.assertEqual(Counter(frames), {0: 36, 2: 36})
        self.assertEqual([frames[i] for i in (0, 36, 60, 68)], [0, 2, 0, 2])

    def test_continuous_source_sound_survives_picture_replacement(self):
        main = sample(self.folder / "main.mp4", [((255, 0, 0), 90)], fps=30, silent_track=True)
        alt = sample(self.folder / "alternate.mp4", [((0, 0, 255), 15)], fps=30)
        middle = dict(source=alt, start=0, end=0.5, duration=1.0,
                      audio=dict(source=main, start=1, end=2))
        clips = [dict(source=main, start=0, end=1), middle, dict(source=main, start=2, end=3)]
        _, video, sound = engine._assemble(clips, self.output)
        self.assertEqual(len(video), 3)
        self.assertEqual(len(sound), 1)
        self.assertEqual((sound[0].start, sound[0].end, sound[0].duration), (0, 3, 3))
        self.assertNotIn("afade", engine._sound_filters(sound[0], 144000, False, False))
        progress = []
        engine.export_video(clips, self.output, lambda f, _: progress.append(f))
        self.assertEqual(progress, sorted(progress))
        self.assertEqual(progress[-1], 1)
        self.assertTrue(engine._probe(self.output).audio)
        self.assertEqual(Counter(colors(self.output)), {0: 60, 2: 30})
        audio = subprocess.check_output([
            *engine._base(), "-loglevel", "error", *engine._input(self.output),
            "-map", "0:a:0", "-vn", "-f", "s16le", "pipe:1",
        ], env=engine._child_env(), creationflags=engine._FLAGS)
        # AAC may have up to one residual codec frame of zero padding.
        self.assertLess(abs(len(audio) // 4 - 144000), 1024)
        self.assertFalse(any(audio))

        clips[1]["audio"] = None
        _, _, sound = engine._assemble(clips, self.output)
        self.assertEqual([a.source for a in sound], [main, None, main])
        self.assertIn("afade=t=out", engine._sound_filters(sound[0], 48000, False, True))
        self.assertIn("afade=t=in", engine._sound_filters(sound[2], 48000, True, False))
        pcm = engine._render_sound(sound, self.folder, 144000, quiet)
        self.assertEqual(pcm.stat().st_size, 144000 * 4)
        self.assertFalse(any(pcm.read_bytes()))
        self.assertEqual(engine._assemble(clips, self.output, True)[2], [])

    def test_retimed_sound_and_crop_validation(self):
        src = sample(self.folder / "source.mp4", [((255, 0, 0), 30)], fps=30, silent_track=True)
        clip = dict(source=src, start=0, end=1, duration=0.3)
        _, _, sound = engine._assemble([clip], self.output)
        self.assertEqual(engine._sound_filters(sound[0], 14400, False, False).count("atempo="), 2)
        engine.export_video([clip], self.output, quiet)
        self.assertTrue(engine._probe(self.output).audio)
        self.assertAlmostEqual(engine._probe(self.output).duration, 0.3, delta=0.02)
        clip["audio"] = None
        engine.export_video([clip], self.output, quiet)
        self.assertFalse(engine._probe(self.output).audio)
        clip["crop"] = dict(size=0.7, points=[[0, 0.8, 0]])
        with self.assertRaises(ValueError):
            engine.export_video([clip], self.output, quiet)
