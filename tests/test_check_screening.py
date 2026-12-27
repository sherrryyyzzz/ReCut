"""Self-contained screening checks. Only test charts and numeric PCM vectors."""
from configs import local

import io
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from algorithms.video import engine
from backend import projects
from scripts import check_screening as qc
from tests.test_mosaic_render import _chart, _stripes
from tests.test_video import sample, quiet


class AudioClockTests(unittest.TestCase):
    def setUp(self):
        # Non-periodic numeric vectors make the correlation lag unique. Nothing
        # is played or saved as audio.
        self.data = np.random.default_rng(314).integers(
            -3000, 3000, size=(2*qc.WINDOW, 2), dtype="<i2")

    def compare(self, vector):
        return qc.compare_audio(io.BytesIO(self.data.tobytes()),
                                io.BytesIO(vector.tobytes()), len(self.data))

    def test_exact_audio_with_aac_tail(self):
        result = self.compare(np.pad(self.data, ((0, 128), (0, 0))))
        self.assertTrue(result["ok"])
        self.assertEqual(result["max_abs_offset_samples"], 0)
        self.assertEqual(result["windows"], 2)
        self.assertFalse(self.compare(self.data[:-1])["ok"])

    def test_latency_and_relative_drift_are_different(self):
        delayed = self.compare(np.roll(self.data, 1440, axis=0))
        self.assertFalse(delayed["ok"])
        self.assertAlmostEqual(delayed["max_abs_offset_ms"], 30)
        self.assertEqual(delayed["start_to_end_drift_ms"], 0)
        changed = np.concatenate([np.roll(a, lag, axis=0) for a, lag in
                                  zip(np.split(self.data, 2), (-720, 720))])
        drifting = self.compare(changed)
        self.assertFalse(drifting["ok"])
        self.assertEqual(drifting["max_abs_offset_ms"], 15)
        self.assertEqual(drifting["start_to_end_drift_ms"], 30)

    def test_no_voice_evidence_is_not_a_sync_pass(self):
        self.data.fill(0)
        result = self.compare(self.data)
        self.assertFalse(result["ok"])
        self.assertEqual(result["status"], "insufficient_signal")
        self.assertIsNone(result["max_abs_offset_ms"])


class CropChecks(unittest.TestCase):
    def test_motion_uses_relative_source_seconds(self):
        chart = np.arange(60*100).reshape(60, 100)
        crop = dict(size=.5, points=[(0., .0, .5), (2., .5, .0)])
        np.testing.assert_equal(qc._window(chart, crop, 1.), chart[15:45, 25:75])
        np.testing.assert_equal(qc._window(chart, crop, 3.), chart[0:30, 50:100])


class MosaicChecks(unittest.TestCase):
    def test_one_frame_absence_checks_clear_region_and_exact_return(self):
        with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as d:
            folder = Path(d)
            dest = folder / "absence.mp4"
            src = _chart(folder/"checker.mp4")
            # One tiny patch at the bottom, outside the usual central check.
            # A one-frame absence becomes two frames after slow motion.
            clip = dict(source=src, start=.5, end=1., duration=1.,
                        mosaic=[[[0., .7, .88, .08, .1]]], mosaic_styles=[dict(kind="black")],
                        mosaic_absent=[[[.233333, .266667]]])
            spans = [dict(shot="s", start=0, end=30, action="mosaic")]
            engine.export_video([clip], dest, quiet)
            report = qc.verify_frames([clip], spans, dest)
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["mosaic_absent_frames"], 2)
            self.assertEqual(report["mosaic_clear_frames"], 2)
            self.assertEqual(report["mosaic_checked_frames"], 30)
            # Find both a stale mask when absent and a late return, even
            # though either would barely affect the whole-frame signature.
            for gaps, frames in [([], [14, 15]), ([[.233333, .3]], [16, 17])]:
                engine.export_video([dict(clip, mosaic_absent=[gaps])], dest, quiet)
                wrong = qc.verify_frames([clip], spans, dest)
                self.assertFalse(wrong["ok"])
                self.assertEqual(wrong["mosaic_mismatches"], 2)
                self.assertEqual([e["frame"] for e in wrong["first_mismatches"]], frames)

    def test_grid_reselection_rejects_one_source_frame_of_early_switching(self):
        with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as d:
            folder = Path(d)
            dest = folder / "switched.mp4"
            source = _stripes(folder/"bars.mp4", 8)
            upper = [[0, 0, .1, .2, .3], [.266666, 0, .1, .2, .3],
                     [.266667, .2, .1, .8, .3]]
            lower = [[0, 0, .6, .2, .3]]
            clip = dict(source=source, start=.5, end=1.5, duration=2., mosaic=[upper, lower],
                        mosaic_widths=[[[0, .2], [.266667, .8]], [[0, .2]]])
            spans = [dict(shot="reselected", start=0, end=60, action="mosaic")]
            engine.export_video([clip], dest, quiet)
            result = qc.verify_frames([clip], spans, dest)
            self.assertTrue(result["ok"], result)
            # Only the grid is early, starting at frame 7/30. With this
            # retiming both output copies of that source frame must fail.
            early = dict(clip, mosaic_widths=[[[0, .2], [.233333, .8]], [[0, .2]]])
            engine.export_video([early], dest, quiet)
            wrong = qc.verify_frames([clip], spans, dest)
            self.assertFalse(wrong["ok"])
            self.assertEqual(wrong["mosaic_mismatches"], 2)
            self.assertEqual([s["frame"] for s in wrong["first_mismatches"]], [14, 15])

    def test_mixed_artwork_and_soft_layers_on_a_moving_portrait(self):
        with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as d:
            folder = Path(d)
            dest = folder / "screen.mp4"
            wide = sample(folder/"wide.mp4", [((0, 0, 0), 15)], fps=30)
            portrait = _chart(folder/"portrait.mp4", 160, 240)
            art = np.zeros((80, 160, 3), dtype=np.uint8)
            art[:, :80] = [40, 45, 225]
            art[:, 80:] = [195, 80, 20]
            path = folder / "sticker.png"
            cv2.imencode(".png", art)[1].tofile(str(path))
            shapes = [[[0., .05, .08, .55, .43], [.5, .4, .25, .35, .39]],
                      [[0., .02, .6, .48, .4]], [[0., .42, .68, .43, .29]],
                      [[0., .5, .35, .3, .1]]]
            styles = [dict(kind="image", path=str(path)), dict(kind="blur", strength=145),
                      dict(kind="coarse", strength=175), dict(kind="black")]
            clips = [dict(source=wide, start=0., end=.5),
                     dict(source=portrait, start=.5, end=1., mosaic=shapes, mosaic_styles=styles)]
            spans = [dict(shot="a", start=0, end=15, action="keep"),
                     dict(shot="b", start=15, end=30, action="mosaic")]
            engine.export_video(clips, dest, quiet, mute=True)
            result = qc.verify_frames(clips, spans, dest)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["mosaic_checked_frames"], 15)
            # A completely covered face rectangle still fails verification
            # when it contains a different style from the one in the plan.
            styles[0] = dict(kind="black")
            wrong = qc.verify_frames(clips, spans, dest)
            self.assertFalse(wrong["ok"])
            self.assertEqual(wrong["mosaic_mismatches"], 15)

    def test_small_missing_mask_is_not_diluted_by_the_rest_of_the_frame(self):
        with tempfile.TemporaryDirectory(dir=local.CACHE/"temp") as d:
            folder = Path(d)
            dest = folder / "screen.mp4"
            main = sample(folder/"wide.mp4", [((0, 0, 0), 15)], fps=30)
            portrait = _chart(folder/"portrait.mp4", 160, 240)
            # The portrait scales to 120x180, then receives side bars. The
            # moving 20x20 patch occupies under 1% of the final frame.
            moving = [[.1, .10, .04, .16, .11], [.9, .60, .76, .16, .11]]
            fixed = [[0., .78, .08, .20, .38]]
            clips = [dict(source=main, start=0., end=.5),
                     dict(source=portrait, start=.5, end=1.5, duration=2.,
                          mosaic=[moving, fixed])]
            spans = [dict(shot="first", start=0, end=15, action="keep"),
                     dict(shot="second", start=15, end=75, action="mosaic")]
            engine.export_video(clips, dest, quiet, mute=True)
            result = qc.verify_frames(clips, spans, dest)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["mosaic_checked_frames"], 60)
            self.assertEqual(result["mosaic_mismatches"], 0)
            # Keep timing, framing and the second mask, but omit the small one.
            engine.export_video([clips[0], dict(clips[1], mosaic=[fixed])], dest, quiet, mute=True)
            wrong = qc.verify_frames(clips, spans, dest)
            self.assertFalse(wrong["ok"])
            self.assertEqual(wrong["mosaic_mismatches"], 60)
            self.assertGreater(wrong["worst_mosaic_mae"], wrong["max_allowed_mae"])


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=local.CACHE/"temp")
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        # Two cameras with different dimensions, orientations and sampling rates.
        main = sample(self.folder/"main.mp4", [((255, 0, 0), 10), ((0, 255, 0), 15)],
                      size=(192, 108), fps=25)
        alt = sample(self.folder/"alt.mp4", [((0, 0, 255), 12)], size=(88, 148), fps=24)
        self.doc = projects.make("screening", "test")
        self.doc["videos"] = [dict(id="main", role="main", source=str(main)),
                              dict(id="alt", role="alt", source=str(alt))]
        self.doc["people"] = [dict(id="p", name="p")]
        self.doc["settings"]["blocked"] = ["p"]
        self.doc["shots"] = [
            dict(id="first", role="main", video="main", start=0, end=.4,
                 people=[], exclude=False, event="A"),
            dict(id="second", role="main", video="main", start=.4, end=1.,
                 people=["p"], exclude=False, event="B"),
            dict(id="swap", role="alt", video="alt", start=0, end=.5,
                 people=[], exclude=False, event="B")]
        self.dest = self.folder / "screen.mp4"

    def test_selected_order_timing_and_aspect_ratio(self):
        clips = projects.clips_for(self.doc, "main")
        engine.export_video(clips, self.dest, quiet)
        report = qc.check(self.doc, self.dest)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["picture"]["frames_by_action"], {"keep": 12, "replace": 18})
        self.assertEqual(report["picture"]["checked_frames"], 30)
        self.assertEqual(report["audio"]["status"], "silent_export")
        # Same total duration, wrong pictures at the expected timestamps.
        engine.export_video(clips[::-1], self.dest, quiet)
        wrong = qc.check(self.doc, self.dest)
        self.assertFalse(wrong["ok"])
        self.assertTrue(wrong["duration_ok"])
        self.assertGreater(wrong["picture"]["mismatches"], 0)

    def test_shortened_video_and_native_length(self):
        clips = projects.clips_for(self.doc, "mute")
        engine.export_video(clips, self.dest, quiet, mute=True)
        self.assertTrue(qc.check(self.doc, self.dest, mode="mute")["ok"])
        shorter = qc.check(self.doc, self.dest, mode="mute", align=True)
        self.assertFalse(shorter["ok"])
        self.assertEqual(shorter["picture"]["decoded_frames"], 27)
        self.assertEqual(shorter["picture"]["expected_frames"], 30)
        self.assertFalse(shorter["duration_ok"])


if __name__ == "__main__":
    unittest.main()
