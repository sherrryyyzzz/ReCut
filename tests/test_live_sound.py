"""Render checks for camera cuts and shared, muted or unrelated mixes."""
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from algorithms.video import engine
from tests.test_video import sample, quiet


def _frame_ids(path):
    """Read each small frame's sampled luminance, allowing H.264 rounding."""
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    result = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return result
            result.append(round((float(frame[45, 80, 0]) - 20) / 20))
    finally:
        cap.release()


class LiveSound(unittest.TestCase):
    def setUp(self):
        engine.TEMP.mkdir(exist_ok=True, parents=True)
        self.tmp = tempfile.TemporaryDirectory(dir=engine.TEMP)
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.a, self.b = (self.folder / name for name in ("a.mp4", "b.mp4"))
        self.dest = self.folder / "edit.mp4"

    def test_fractional_frame_phase_survives_camera_edits(self):
        # Both cameras record the same counter. The 30 Hz export should have
        # the same frame sequence at every switch as a single uninterrupted take.
        for rate in (25, 24):
            with self.subTest(rate=rate):
                sample(self.a, [((20 + (i % 10) * 20,) * 3, 1) for i in range(60)],
                       size=(160, 90), fps=rate)
                shutil.copyfile(self.a, self.b)
                engine.export_video([dict(source=self.a, start=0, end=60/rate)], self.dest, quiet)
                expected = _frame_ids(self.dest)
                self.assertEqual(len(expected), 60*30//rate)
                edges = [0, 8, 19, 25, 32, 41, 49, 60]
                clips = [dict(source=self.b if i % 2 else self.a, start=a/rate, end=b/rate)
                         for i, (a, b) in enumerate(zip(edges, edges[1:]))]
                engine.export_video(clips, self.dest, quiet)
                self.assertEqual(_frame_ids(self.dest), expected)

    def test_one_mix_two_pictures_no_extra_fade(self):
        for path, color in [(self.a, (250, 0, 0)), (self.b, (0, 0, 250))]:
            sample(path, [(color, 50)], fps=25, size=(160, 90), silent_track=True)
        clips = [dict(source=src, start=i/2, end=(i+1)/2)
                 for i, src in enumerate([self.a, self.b, self.a, self.b])]
        with patch.object(engine, "_audio_digest", wraps=engine._audio_digest) as signature:
            _, video, audio = engine._assemble(clips, self.dest)
            self.assertEqual(signature.call_count, 2)
        self.assertEqual(len(video), 4)
        self.assertEqual(len(audio), 1)
        self.assertEqual((audio[0].start, audio[0].end), (0, 2))
        self.assertNotIn("afade", engine._sound_filters(audio[0], 96000, False, False))
        # A deliberate mute between identical mixes must remain a gap.
        clips[1]["audio"] = None
        _, _, separated = engine._assemble(clips, self.dest)
        self.assertEqual([s.source for s in separated], [self.a, None, self.a])
        self.assertEqual([s.duration for s in separated], [.5, .5, 1.])
        rendered = engine._render_sound(separated, self.folder, 96000, quiet)
        self.assertEqual(rendered.stat().st_size, 96000*4)
        self.assertFalse(np.fromfile(rendered, dtype="<i2").any())

    def test_unrelated_or_unverified_recordings_stay_separate(self):
        def join(start=1., duration=1.):
            shots = [engine._Span(self.a, 0, 1, 1),
                     engine._Span(self.b, start, start+1, duration)]
            media = {src: engine._Media(160, 90, 4., True) for src in (self.a, self.b)}
            return engine._join_shared_audio(shots, media)

        with patch.object(engine, "_audio_digest", side_effect=[b"diff-A", b"diff-B"]):
            self.assertEqual(len(join()), 2)
        with patch.object(engine, "_audio_digest", return_value=None):
            self.assertEqual(len(join()), 2)
        with patch.object(engine, "_audio_digest", return_value=b"same") as signature:
            self.assertEqual(len(join(start=1.+1/48000)), 2)
            self.assertEqual(len(join(start=.9)), 2)
            self.assertEqual(len(join(duration=.8)), 2)
            signature.assert_not_called()

    def test_decode_margin_stays_outside_the_sound_edit(self):
        for start in (.00711, 1.024, 2.141667, 12.321001):
            with self.subTest(start=start):
                span = engine._Span(self.a, start, start+.423451, .423451)
                seek = engine._audio_seek(span)
                self.assertEqual(seek, int(seek))
                self.assertLessEqual(seek, max(0, start-.08))
                first = round(start*48000) - seek*48000
                last = round(span.end*48000) - seek*48000
                filters = engine._sound_filters(span, last-first, True, True).split(",")
                self.assertTrue(filters[0].startswith("aresample=48000:"))
                self.assertEqual(filters[1], f"atrim=start_sample={first}:end_sample={last}")
                self.assertIn(f"atrim=end_sample={last-first}", filters)
