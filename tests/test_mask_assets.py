"""Check mask uploads in disposable project directories, without a database."""
import hashlib
import os
from pathlib import Path
import stat
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib

import cv2
import numpy as np

from backend import mask_assets as masks


def encoded(image, ext=".png", options=()):
    return cv2.imencode(ext, image, list(options))[1].tobytes()


def insert_chunk(png, name, value):
    chunk = struct.pack(">I", len(value)) + name + value + struct.pack(">I", zlib.crc32(name+value))
    return png[:33] + chunk + png[33:]


class TestMaskAssets(unittest.TestCase):
    def setUp(self):
        cache = Path(__file__).resolve().parents[1] / "cache" / "temp"
        cache.mkdir(exist_ok=True, parents=True)
        self.projects = Path(self.enterContext(tempfile.TemporaryDirectory(dir=cache)))
        self.enterContext(patch.object(masks, "PROJECTS", self.projects))
        self.pid = "a0123456789bcdef"
        for name in ("demo", "edge", "sync", self.pid):
            (self.projects / name).mkdir()
        self.sample = np.full((12, 14, 3), [21, 55, 188], np.uint8)
        self.png = encoded(self.sample)

    def test_uploaded_alpha_is_flattened_and_metadata_does_not_change_id(self):
        rgba = np.array([[[0, 11, 233, 0], [100, 111, 222, 128], [98, 71, 201, 255]]], np.uint8)
        data = encoded(rgba)
        tagged = insert_chunk(data, b"tEXt", b"Author\0private-camera-name")
        token = masks.store_image(self.pid, tagged)
        self.assertRegex(token, r"^image:[0-9a-f]{32}$")
        path = masks.image_path(self.pid, token)
        self.assertEqual(path.parent, self.projects / self.pid / "masks")
        self.assertNotIn(b"private-camera-name", path.read_bytes())
        self.assertEqual(token[6:], hashlib.sha256(path.read_bytes()).hexdigest()[:32])
        actual = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(actual, [[[34, 25, 23], [67, 68, 123], [98, 71, 201]]])
        self.assertEqual(masks.store_image(self.pid, data), token)
        self.assertEqual(masks.store_image(self.pid, encoded(actual)), token)
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_jpeg_baseline_and_progressive_and_grayscale_png(self):
        for pid, progressive in (("demo", 0), ("edge", 1)):
            jpg = encoded(self.sample, ".jpg", [cv2.IMWRITE_JPEG_PROGRESSIVE, progressive])
            style = masks.store_image(pid, jpg)
            path = masks.image_path(pid, style)
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG"))
            self.assertEqual(masks.recent(pid), [style])
        style = masks.store_image("sync", encoded(np.full((2, 1024), 65535, np.uint16)))
        path = masks.image_path("sync", style)
        pixels = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        self.assertEqual(pixels.shape, (2, 1024, 3))
        self.assertTrue(np.all(pixels == 255))

    def test_reject_before_decode(self):
        too_tall = np.zeros((1025, 16, 3), np.uint8)
        too_wide = too_tall.transpose(1, 0, 2)
        jpeg = encoded(self.sample, ".jpg")
        invalid = [None, b"", b"GIF89a", self.png[:-5], jpeg[:-2],
                   self.png + b"x"*(masks.MAX_BYTES+1-len(self.png)),
                   insert_chunk(self.png, b"acTL", struct.pack(">II", 2, 0)),
                   encoded(too_tall), encoded(too_wide), encoded(too_tall, ".jpg"),
                   encoded(too_wide, ".jpg", [cv2.IMWRITE_JPEG_PROGRESSIVE, 1])]
        with patch.object(cv2, "imdecode", side_effect=AssertionError("unexpected decoder call")):
            for index, payload in enumerate(invalid):
                with self.subTest(index=index), self.assertRaisesRegex(ValueError, "[一-鿿]"):
                    masks.store_image(self.pid, payload)
        self.assertEqual(list((self.projects / self.pid).iterdir()), [])

    def test_decoder_failure_is_a_user_facing_error(self):
        with patch.object(cv2, "imdecode", side_effect=cv2.error("decoder error")):
            with self.assertRaisesRegex(ValueError, "JPEG"):
                masks.store_image("demo", self.png)
        self.assertEqual(masks.recent("demo"), [])

    def test_static_masks_need_no_project(self):
        for style in ("smile", "kitten"):
            path = masks.image_path("no-folder", style)
            self.assertEqual(path, masks.ROOT / "frontend" / "masks" / (style + ".png"))
            pixels = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            self.assertEqual(pixels.shape, (640, 640, 3))

    def test_traversal_missing_project_and_cross_project_rejected(self):
        style = masks.store_image("demo", self.png)
        for pid in ("../demo", "demo/../sync", "..\\demo", "c:/demo", "", "0123456789abcdef"):
            with self.subTest(pid=pid), self.assertRaises(ValueError):
                masks.store_image(pid, self.png)
            with self.subTest(pid=pid), self.assertRaises(ValueError):
                masks.recent(pid)
        for invalid in (None, "image:", style.upper(), style+"00", style+"/..", "../smile", "smile.png"):
            with self.subTest(style=invalid), self.assertRaises(ValueError):
                masks.image_path("demo", invalid)
        with self.assertRaises(ValueError):
            masks.image_path(self.pid, style)
        self.assertEqual(masks.recent(self.pid), [])

    def test_tampered_picture_is_unavailable_and_not_overwritten(self):
        style = masks.store_image("demo", self.png)
        path = masks.image_path("demo", style)
        changed = encoded(255 - self.sample)
        path.write_bytes(changed)
        with self.assertRaises(ValueError):
            masks.image_path("demo", style)
        self.assertEqual(masks.recent("demo"), [])
        with self.assertRaises(ValueError):
            masks.store_image("demo", self.png)
        self.assertEqual(path.read_bytes(), changed)

    def test_recent_returns_eight_verified_styles_by_modification_time(self):
        styles = []
        for i in range(10):
            style = masks.store_image(self.pid, encoded(self.sample+i))
            styles.append(style)
            path = masks.image_path(self.pid, style)
            os.utime(path, (1700000000+i, 1700000000+i))
        (path.parent / "other.png").write_bytes(self.png)
        (path.parent / ("0"*32 + ".png")).write_bytes(self.png)
        self.assertEqual(masks.recent(self.pid), styles[::-1][:8])
        self.assertEqual(masks.store_image(self.pid, self.png), styles[0])
        self.assertEqual(masks.recent(self.pid), [styles[0]] + styles[::-1][:7])

    def test_directory_links_and_linked_files_are_not_followed(self):
        style = masks.store_image("demo", self.png)
        real = masks.image_path("demo", style)
        link = self.projects / self.pid / "masks"
        try:
            link.symlink_to(real.parent, target_is_directory=True)
        except OSError:
            # Windows without permission to create links. Simulate a junction
            # using the reparse flag returned by lstat on Python 3.11.
            link.mkdir()
            original = Path.lstat
            def fake_lstat(path):
                result = original(path)
                if path == link:
                    return type("Junction", (), dict(st_mode=result.st_mode,
                                st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT))()
                return result
            self.enterContext(patch.object(Path, "lstat", fake_lstat))
        with self.assertRaises(ValueError):
            masks.store_image(self.pid, self.png)
        with self.assertRaises(ValueError):
            masks.image_path(self.pid, style)
        with self.assertRaises(ValueError):
            masks.recent(self.pid)
        os.link(real, self.projects / "edge" / "alias.png")
        with self.assertRaises(ValueError):
            masks.image_path("demo", style)
        self.assertEqual(masks.recent("demo"), [])
