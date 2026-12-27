"""Check actual exported pixels, audio and cut boundaries on local charts."""
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from algorithms.video import engine
from tests.test_live_sound import _frame_ids
from tests.test_video import quiet, sample


def _chart(path, width=320, height=180):
    # High-frequency texture has high contrast unmasked and low contrast
    # when averaged into large blocks. The added audio tests track joining.
    y, x = np.indices((height, width))
    checker = (((x // 2 + y // 2) % 2) * 216 + 18).astype(np.uint8)
    frame = np.repeat(checker[:, :, None], 3, axis=2)
    cmd = [*engine._base(), "-loglevel", "error", "-f", "rawvideo",
           "-s", f"{width}x{height}", "-r", "30", "-pix_fmt", "rgb24", "-i", "pipe:0",
           "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-shortest", "-c:a", "aac",
           *engine._H264, "-crf", "14", str(path)]
    subprocess.run(cmd, input=frame.tobytes() * 60, check=True, env=engine._child_env(),
                   creationflags=engine._FLAGS)
    return path


def _frames(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame[:, :, 0]
    finally:
        cap.release()


def _stripes(path, stripe):
    """Narrow masks retain vertical bars, wider grids average them away."""
    y, x = np.indices((180, 320))
    colors = (32 + 144*((x//stripe) % 2) + 60*((y//2) % 2)).astype(np.uint8)
    frame = np.repeat(colors[:, :, None], 3, axis=2)
    subprocess.run([*engine._base(), "-loglevel", "error", "-f", "rawvideo",
                    "-s", "320x180", "-r", "30", "-pix_fmt", "rgb24", "-i", "pipe:0",
                    *engine._H264, "-crf", "12", str(path)], input=frame.tobytes()*48,
                   check=True, env=engine._child_env(), creationflags=engine._FLAGS)
    return path


class TestMosaicRender(unittest.TestCase):
    def setUp(self):
        engine.TEMP.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=engine.TEMP)
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.dst = self.folder / "out.mp4"

    def test_moving_and_static_masks_before_retiming(self):
        src = _chart(self.folder / "source.mp4")
        # The first mask moves between 0.2 and 0.8 s and holds at both ends.
        # The second covers a different person in the lower part of the image.
        masks = [[[.2, .05, .05, .2, .4], [.8, .75, .05, .2, .4]],
                 [[0, .25, .55, .25, .4]]]
        clip = dict(source=src, start=.5, end=1.5, duration=2., mosaic=masks)
        engine.export_video([clip], self.dst, quiet)
        frames = list(_frames(self.dst))
        self.assertEqual(len(frames), 60)
        for i, frame in enumerate(frames):
            # Each input frame appears twice in this slow-motion export.
            source_t = (i // 2) / 30
            left = round(16 + 224 * np.clip((source_t - .2) / .6, 0, 1))
            box = frame[15:75, left+4:left+60]
            self.assertLess(box.std(), 16, i)
            self.assertAlmostEqual(box.mean(), 126, delta=15)
            self.assertLess(frame[104:160, 86:154].std(), 16)
            self.assertGreater(frame[104:160, 200:260].std(), 75)
            if i in (0, 30, 59):
                other = 224 if i == 0 else 16
                self.assertGreater(frame[15:75, other:other+64].std(), 75)

    def test_separate_picture_spans_and_unbroken_audio(self):
        src = _chart(self.folder / "source.mp4")
        # Enough keys to exercise FFmpeg's external filter script path.
        masks = [[[i / 30, .3, .2, .2 + i / 120, .6] for i in range(31)]]
        clips = [dict(source=src, start=0, end=.5),
                 dict(source=src, start=.5, end=1.5, mosaic=masks),
                 dict(source=src, start=1.5, end=2.)]
        _, picture, sound = engine._assemble(clips, self.dst)
        self.assertEqual(len(picture), 3)
        self.assertEqual(len(sound), 1)
        self.assertEqual((sound[0].start, sound[0].end), (0, 2))
        engine.export_video(clips, self.dst, quiet)
        self.assertTrue(engine._probe(self.dst).audio)
        frames = list(_frames(self.dst))
        self.assertEqual(len(frames), 60)
        for i, frame in enumerate(frames):
            contrast = frame[40:140, 110:150].std()
            if 15 <= i < 45:
                self.assertLess(contrast, 16, i)
            else:
                self.assertGreater(contrast, 75, i)
        self.assertGreater(frames[15][45:140, 183:213].std(), 75)
        self.assertLess(frames[44][45:140, 183:213].std(), 16)

    def test_mask_coordinates_exclude_padding(self):
        wide = sample(self.folder / "wide.mp4", [((0, 0, 0), 15)], fps=30)
        tall = _chart(self.folder / "tall.mp4", 120, 180)
        clips = [dict(source=wide, start=0, end=.5),
                 dict(source=tall, start=0, end=.5, mosaic=[[[0, 0, 0, .5, 1]]])]
        engine.export_video(clips, self.dst, quiet, mute=True)
        self.assertFalse(engine._probe(self.dst).audio)
        frames = list(_frames(self.dst))
        self.assertEqual(len(frames), 30)
        for frame in frames[15:]:
            self.assertLess(frame[:, :90].mean(), 5)
            self.assertLess(frame[:, 105:155].std(), 16)
            self.assertAlmostEqual(frame[:, 105:155].mean(), 126, delta=15)
            self.assertGreater(frame[:, 165:215].std(), 75)

    def test_styles_and_strength_change_real_block_sizes(self):
        # The chart is a smooth ramp. The number of jumps measures the
        # block count, unlike a uniform picture that all styles could match.
        source = self.folder / "ramp.mp4"
        x = np.linspace(12, 242, 320, dtype=np.uint8)
        picture = np.broadcast_to(x[None, :, None], (180, 320, 3))
        subprocess.run([*engine._base(), "-loglevel", "error", "-f", "rawvideo",
                        "-s", "320x180", "-r", "30", "-pix_fmt", "rgb24", "-i", "pipe:0",
                        *engine._H264, "-crf", "12", str(source)], input=picture.tobytes()*12,
                       check=True, env=engine._child_env(), creationflags=engine._FLAGS)
        base = dict(source=source, start=0, end=.4, mosaic=[[[0, 0, 0, 1, 1]]])
        styles = [dict(kind="pixel"), dict(kind="coarse"), dict(kind="coarse", strength=200),
                  dict(kind="blur"), dict(kind="black")]
        clips = [dict(base, mosaic_styles=[style]) for style in styles]
        engine.export_video(clips, self.dst, quiet)
        frames = list(_frames(self.dst))
        self.assertEqual(len(frames), 60)
        for i, jumps in enumerate([7, 3, 1, 0, 0]):
            row = frames[12*i+5].mean(axis=0)
            self.assertEqual((np.diff(row) > 10).sum(), jumps, styles[i])
        self.assertGreater(np.ptp(frames[40]), 135)  # Soft grid preserves broad colors.
        self.assertAlmostEqual(frames[-1].mean(), 34, delta=4)

    def test_image_cover_and_later_overlapping_layer(self):
        src = _chart(self.folder / "input.mp4")
        # Only the red middle of the wide image should be visible if the
        # entire tall rectangle is covered without stretching or letterboxing.
        art = np.zeros((80, 320, 3), np.uint8)
        art[:, :, 0] = 255
        art[:, 120:200] = [0, 0, 245]
        filename = self.folder / "自定义.png"
        cv2.imencode(".png", art)[1].tofile(str(filename))
        masks = [[[0., .05, .1, .16, .8], [1., .75, .1, .24, .8]],
                 [[0., .1, .55, .8, .3]]]
        styles = [dict(kind="image", path=str(filename)), dict(kind="black")]
        clip = dict(source=src, start=.5, end=1.5, duration=2., mosaic=masks, mosaic_styles=styles)
        engine.export_video([clip], self.dst, quiet)
        self.assertTrue(engine._probe(self.dst).audio)
        cap = cv2.VideoCapture(str(self.dst))
        try:
            for i in range(60):
                ok, frame = cap.read()
                self.assertTrue(ok)
                f = (i//2)/30
                left, right = round((.05+.7*f)*320), round((.21+.78*f)*320)
                red = frame[24:88, left+4:right-4]
                self.assertGreater(red[:, :, 2].mean(), 230, i)
                self.assertLess(red[:, :, 0].mean(), 12, i)
                np.testing.assert_allclose(frame[110:145, 45:275].mean(axis=(0, 1)),
                                           [34, 25, 23], atol=6)
                self.assertGreater(frame[:12].std(), 70)
        finally:
            cap.release()

    def test_fractional_phase_and_audio_preserved_across_style_changes(self):
        source = sample(self.folder / "frame-count.mp4",
                        [((20 + (i % 10)*20,) * 3, 1) for i in range(48)],
                        size=(160, 90), fps=24, silent_track=True)
        engine.export_video([dict(source=source, start=0., end=2.)], self.dst, quiet)
        reference = _frame_ids(self.dst)
        edges = [0, 9, 19, 28, 48]
        clips = [dict(source=source, start=a/24, end=b/24, mosaic=[[[0, 0, 0, .25, 1]]],
                      mosaic_styles=[{"kind": kind}])
                 for (a,b), kind in zip(zip(edges, edges[1:]), ("pixel","blur","black","blur"))]
        self.assertEqual(len(engine._assemble(clips, self.dst)[2]), 1)
        engine.export_video(clips, self.dst, quiet)
        self.assertEqual(_frame_ids(self.dst), reference)

    def test_invalid_or_transparent_styles_are_not_rendered(self):
        src = sample(self.folder / "input.mp4", [((1, 2, 3), 15)], fps=30)
        blank = self.folder / "blank.png"
        cv2.imencode(".png", np.zeros((8, 8, 4), np.uint8))[1].tofile(str(blank))
        clip = dict(source=src, start=0., end=.5, mosaic=[[[0., .1, .1, .5, .5]]])
        for styles in (None, [], [None], [{"kind": "pixel"}]*2, [{"kind": "none"}],
                       [{"kind": "pixel", "strength": 59}], [{"kind": "blur", "strength": 201}],
                       [{"kind": "pixel", "strength": 100.1}], [{"kind": "black", "strength": 80}],
                       [{"kind": "image", "path": str(blank)}],
                       [{"kind": "image", "path": "missing.png"}]):
            with self.subTest(styles=styles), self.assertRaises(ValueError):
                engine.export_video([dict(clip, mosaic_styles=styles)], self.dst, quiet)
        self.assertFalse(self.dst.exists())

    def test_reselect_switches_geometry_and_grid_on_exact_source_frame(self):
        src = _stripes(self.folder / "switch.mp4", 8)
        upper, lower = [[0, 0, .1, .2, .3]], [[0, 0, .6, .2, .3]]
        clip = dict(source=src, start=.5, end=1.5, duration=2., mosaic=[upper, lower])
        engine.export_video([clip], self.dst, quiet)
        original = list(_frames(self.dst))
        # Source frame 8/30 rounds to .266667. At half speed this is output
        # frame 16. A one-microsecond key pair must not pan between targets.
        switch = upper + [[.266666, 0, .1, .2, .3], [.266667, .2, .1, .8, .3]]
        edited = dict(clip, mosaic=[switch, lower],
                      mosaic_widths=[[[0, .2], [.266667, .8]], [[0, .2]]])
        engine.export_video([edited], self.dst, quiet)
        frames = list(_frames(self.dst))
        self.assertEqual(len(frames), 60)
        for i, frame in enumerate(frames):
            if i < 16:
                self.assertLess(cv2.absdiff(frame, original[i]).mean(), 6, i)
                self.assertGreater(frame[25:63, :56].std(), 60, i)
                self.assertLess(frame[25:63, :56].std(axis=0).mean(), 8, i)
                self.assertGreater(frame[25:63, 80:300].std(), 60, i)
            else:
                self.assertLess(frame[25:63, 80:300].std(), 8, i)
                self.assertGreater(frame[25:63, :56].std(axis=0).mean(), 20, i)
            # The second person keeps their original grid for all 60 frames.
            self.assertLess(cv2.absdiff(frame[112:156, :56], original[i][112:156, :56]).mean(), 6, i)

    def test_blur_and_coarse_profiles_include_reselection_at_zero(self):
        src = _stripes(self.folder / "profiles.mp4", 16)
        upper = [[0, 0, .1, .2, .3], [.199999, 0, .1, .2, .3], [.2, 0, .1, .8, .3]]
        lower = [[0, 0, .6, .8, .3]]
        clip = dict(source=src, start=0., end=.5, mosaic=[upper, lower],
                    mosaic_styles=[dict(kind="blur"), dict(kind="coarse")],
                    mosaic_widths=[[[0, .2], [.2, .8]], [[0, .8]]])
        engine.export_video([clip], self.dst, quiet)
        frames = list(_frames(self.dst))
        self.assertEqual(len(frames), 15)
        for i, frame in enumerate(frames):
            if i < 6:
                self.assertGreater(frame[25:63, :58].std(), 25, i)
            else:
                self.assertLess(frame[25:63, :240].std(), 8, i)
            self.assertLess(frame[112:156, :240].std(), 8, i)

    def test_invalid_width_profiles_do_not_render(self):
        src = sample(self.folder / "source.mp4", [((20, 30, 40), 30)], fps=30)
        base = dict(source=src, start=0., end=1.)
        clip = dict(base, mosaic=[[[0, 0, 0, 1, 1]]])
        bad = [None, [], [[]], [[[0, .2]], [[0, .3]]], [[[.2, .3]]],
               [[[0, 1], [.3, .2], [.3, .4]]], [[[0, 1], [.8, .3], [.3, .7]]],
               [[[0, 1], [1.01, .5]]], [[[-1, 1]]], [[[0, 0]]], [[[0, 1.01]]],
               [[[0, float("nan")]]], [[[0, True]]], [[[False, 1]]], [[[0, ".3"]]],
               [[[0, 1], [float("inf"), .2]]], [[[0]]], [[[0, 1, 1]]]]
        for widths in bad:
            with self.subTest(widths=widths), self.assertRaises(ValueError):
                engine.export_video([dict(clip, mosaic_widths=widths)], self.dst, quiet)
        with self.assertRaises(ValueError):
            engine.export_video([dict(base, mosaic_widths=[[[0, 1]]])], self.dst, quiet)
        self.assertFalse(self.dst.exists())

    def test_absence_is_half_open_and_retimes_with_source_frames(self):
        src = _stripes(self.folder / "away.mp4", 8)
        # At source frame 8 the upper person leaves. At frame 16 they
        # return elsewhere, with a different grid. The lower person stays.
        upper = [[0, 0, .1, .2, .3], [.533332, 0, .1, .2, .3],
                 [.533333, .2, .1, .8, .3]]
        lower = [[0, 0, .6, .2, .3]]
        clip = dict(source=src, start=.5, end=1.5, duration=2., mosaic=[upper, lower],
                    mosaic_widths=[[[0, .2], [.533333, .8]], [[0, .2]]],
                    mosaic_absent=[[[.266667, .533333]], []])
        engine.export_video([clip], self.dst, quiet)
        frames = list(_frames(self.dst))
        self.assertEqual(len(frames), 60)
        for i, frame in enumerate(frames):
            left = frame[26:64, 4:58]
            right = frame[26:64, 80:300]
            bottom = frame[115:150, 4:58]
            self.assertGreater(bottom.std(), 60, i)
            self.assertLess(bottom.std(axis=0).mean(), 8, i)
            if i < 16:
                self.assertLess(left.std(axis=0).mean(), 8, i)
                self.assertGreater(left.std(), 60, i)
            else:
                self.assertGreater(left.std(axis=0).mean(), 20, i)
            if i < 32:
                self.assertGreater(right.std(), 60, i)
            else:
                self.assertLess(right.std(), 8, i)

    def test_overlapping_image_and_black_skip_only_the_requested_layer(self):
        src = _chart(self.folder / "input.mp4")
        art = self.folder / "gray.png"
        cv2.imencode(".png", np.full((16, 24, 3), 215, np.uint8))[1].tofile(str(art))
        # Both layers cover the same area. Only frame 8 should expose the
        # underlying checkerboard. Frame 9 immediately restores the image.
        path = [[0, .1, .1, .5, .6]]
        clip = dict(source=src, start=0., end=.5, mosaic=[path, path],
                    mosaic_styles=[dict(kind="image", path=str(art)), dict(kind="black")],
                    mosaic_absent=[[[0, .1], [.266667, .3]], [[.2, .4]]])
        engine.export_video([clip], self.dst, quiet)
        self.assertTrue(engine._probe(self.dst).audio)
        frames = list(_frames(self.dst))
        self.assertEqual(len(frames), 15)
        for i, frame in enumerate(frames):
            area = frame[30:115, 48:175]
            if i == 8:
                self.assertGreater(area.std(), 80)
                self.assertGreater(frame.std(), 80)
            else:
                self.assertLess(area.std(), 8)
                self.assertAlmostEqual(area.mean(), 215 if 6 <= i < 12 else 34, delta=6)
            self.assertGreater(frame[25:160, 200:].std(), 80)

    def test_invalid_absences_including_all_sampled_frames_fail_closed(self):
        src = sample(self.folder / "input.mp4", [((15, 60, 120), 30)], fps=30)
        clip = dict(source=src, start=0., end=1., mosaic=[[[0, 0, 0, 1, 1]]])
        invalid = [None, [], [None], [[], []], [[[]]], [[[.2]]], [[[.1, .2, .3]]],
                   [[[".2", .3]]], [[[False, .2]]], [[[-.1, .5]]], [[[.5, .5]]],
                   [[[.6, .2]]], [[[.7, 1.01]]], [[[0, float("inf")]]], [[[float("nan"), 1]]],
                   [[[.5, .7], [.1, .2]]], [[[.1, .3], [.2, .4]]],
                   [[[0., 1.]]], [[[0., .5], [.5, 1.]]], [[[0., .99]]]]
        for ranges in invalid:
            with self.subTest(ranges=ranges), self.assertRaises(ValueError):
                engine.export_video([dict(clip, mosaic_absent=ranges)], self.dst, quiet)
        self.assertFalse(self.dst.exists())
        # Touching intervals that cover only part of the shot are valid.
        clip["mosaic_absent"] = [[[.2, .6], [.6, 1.]]]
        engine.export_video([clip], self.dst, quiet)
        self.assertEqual(len(list(_frames(self.dst))), 30)

    def test_bad_paths_never_fall_back_to_unmasked_video(self):
        src = sample(self.folder / "input.mp4", [((1, 2, 3), 30)], fps=30)
        clip = dict(source=src, start=0, end=1)
        valid = [0, .1, .2, .3, .4]
        for bad in (None, [], [[]], [[valid, valid]], [[valid, [.1, 0, 0, -1, 1]]],
                    [[[0, 0, 0, float('nan'), 1]]], [[[0, .7, 0, .6, 1]]],
                    [[[-.01, .1, .2, .3, .4]]], [[[1.1, .1, .2, .3, .4]]],
                    [[[0, .1, .2, .3]]], [[[0, .1, .2, "x", .4]]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                engine.export_video([{**clip, "mosaic": bad}], self.dst, quiet)
        with self.assertRaises(ValueError):
            engine.export_video([dict(clip, mosaic=[[valid]], crop={"size": .8})],
                                self.dst, quiet)
        self.assertFalse(self.dst.exists())
