"""In-memory tests for the mask editor's fallback, with no media writes."""
import stat
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from backend import mask_frames as frames


class TestMaskFrames(unittest.TestCase):
    def test_blocked_paths_are_never_decoded(self):
        for pid, name in [
            ("../demo", "proxy/v1.mp4"), ("demo", "raw/master.mp4"),
            ("demo", "proxy/../raw/main.mp4"), ("demo", "proxy/camera.avi"),
            ("demo", "proxy/other/clip.mp4"), ("demo", "proxy/camera.mp4:stream"),
            ("demo", "https://example.invalid/clip.mp4"), ("demo", None),
        ]:
            with self.subTest(pid=pid, name=name), self.assertRaises(ValueError):
                frames._proxy(pid, name)

    def test_reject_links_and_redirected_folders(self):
        proxy = frames.PROJECTS / "demo" / "proxy" / "main.mp4"
        for resolved, links in [(proxy.parent.parent / "main.mp4", 1), (proxy, 2)]:
            info = SimpleNamespace(st_mode=stat.S_IFREG, st_nlink=links)
            with (patch.object(type(proxy), "resolve", return_value=resolved),
                  patch.object(type(proxy), "lstat", return_value=info),
                  self.assertRaises(ValueError)):
                frames._proxy("demo", "proxy/main.mp4")

    def test_single_decoder_and_no_queued_seeks(self):
        with frames._gate, patch.object(frames.cv2, "VideoCapture") as opened:
            with self.assertRaises(BlockingIOError):
                frames.jpeg("demo", "main_1", .1)
            opened.assert_not_called()

    def test_frame_selection_uses_pts_not_nominal_rate(self):
        reader = frames._Reader()
        # Nominal 25 fps, actual decoded timestamps span both sides of a cut.
        timeline = [(0, "intro"), (.02, "a"), (.12, "b"), (.15, "next shot")]
        with (patch.object(frames.cv2, "VideoCapture") as opened,
              patch.object(reader, "_read", side_effect=timeline)):
            opened.return_value.get.return_value = 25
            try:
                self.assertEqual(reader.frame(("proxy",), .02, .15, .01), "a")
                self.assertEqual(reader.frame(("proxy",), .02, .15, .095), "a")
                self.assertEqual(reader.frame(("proxy",), .02, .15, .1), "b")
                self.assertEqual(reader.frame(("proxy",), .02, .15, .13), "b")
                opened.assert_called_once()
            finally:
                reader.close()
            opened.return_value.release.assert_called_once()
