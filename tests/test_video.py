"""Self-contained tests: colored rectangles and silence, no external media."""
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from algorithms.video import engine


def quiet(*args):
    pass


def sample(path: Path, blocks, size=(320, 180), fps=25, silent_track=False):
    w, h = size
    cmd = [*engine._base(), "-loglevel", "error", "-f", "rawvideo", "-s", f"{w}x{h}",
           "-r", str(fps), "-pix_fmt", "rgb24", "-i", "pipe:0"]
    if silent_track:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-shortest", "-c:a", "aac"]
    cmd += [*engine._H264, "-crf", "18", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, cwd=engine.ROOT, env=engine._child_env(),
                          creationflags=engine._FLAGS) as ff:
        for color, n in blocks:
            pixels = bytes(color) * (w * h)
            for _ in range(n):
                ff.stdin.write(pixels)
    if ff.returncode != 0:
        raise RuntimeError("无法创建测试素材")
    return path


def colors(video: Path):
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            h, w = frame.shape[:2]
            yield int(np.argmax(frame[h // 2, w // 2, ::-1]))
    finally:
        cap.release()


class Faces:
    def __init__(self):
        self.calls = []

    def add(self, frame, t):
        self.calls.append((frame.shape, t))
        self.last_boxes={"p1":[.03,.12,.07,.1]}
        return ["p1"] if int(np.argmax(frame[0, 0])) == 1 else []


class TestVideo(unittest.TestCase):
    def setUp(self):
        engine.TEMP.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir=engine.TEMP)
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.rgb = sample(self.folder / "片段 01.mp4",
                          [((255, 0, 0), 26), ((0, 255, 0), 24), ((0, 0, 255), 25)])

    def test_analyze_and_cut(self):
        seen = []
        faces = Faces()
        result = engine.analyze(self.rgb, self.folder, "v1", faces, lambda f, msg: seen.append(f))
        self.assertEqual((result["width"], result["height"]), (320, 180))
        self.assertFalse(result["audio"])
        self.assertAlmostEqual(result["duration"], 3)
        self.assertEqual([s["start"] for s in result["shots"]], [0., 1.04, 2.])
        self.assertEqual([s["people"] for s in result["shots"]], [[], ["p1"], []])
        self.assertEqual(result["shots"][1]["tracks"]["p1"][0],[0.,.03,.12,.07,.1])
        self.assertEqual(result["shots"][2]["tracks"],{})
        self.assertEqual(len(result["shots"][0]["tail"]),144)
        self.assertTrue((self.folder / result["proxy"]).exists())
        for item in result["shots"]:
            self.assertTrue((self.folder / item["thumb"]).is_file())
            self.assertAlmostEqual(np.linalg.norm(item["feature"]), 1, places=4)
        self.assertGreaterEqual(len(faces.calls), 6)
        self.assertEqual(seen, sorted(seen))
        self.assertEqual(seen[-1], 1)
        keep = [dict(s, source=str(self.rgb)) for s in result["shots"] if not s["people"]]
        dst = self.folder / "安静版.mp4"
        output_progress = []
        engine.export_video(keep, dst, lambda f, msg: output_progress.append(f))
        self.assertEqual(output_progress, sorted(output_progress))
        self.assertEqual(output_progress[-1], 1)
        media = engine._probe(dst)
        self.assertFalse(media.audio)
        self.assertAlmostEqual(media.duration, 2.04, delta=0.04)
        seq = list(colors(dst))
        self.assertEqual(set(seq), {0, 2})
        self.assertEqual(seq[0], 0)
        self.assertEqual(seq[-1], 2)

    def test_mixed_orientation_and_audio(self):
        portrait = sample(self.folder / "竖屏.mp4", [((0, 255, 0), 30)], (180, 360), 30, True)
        result = engine.analyze(portrait, self.folder, "v2", None, quiet)
        self.assertTrue(result["audio"])
        self.assertEqual(len(result["shots"]), 1)
        clips = [
            {"source": self.rgb, "start": 2.2, "end": 2.7},
            {"source": portrait, "start": 0.1, "end": 0.8},
            {"source": self.rgb, "start": 0.1, "end": 0.8},
        ]
        dst = self.folder / "mixed.mp4"
        for mute in (False, True):
            engine.export_video(clips, dst, quiet, mute=mute)
            media = engine._probe(dst)
            self.assertEqual(media.audio, not mute)
            self.assertAlmostEqual(media.duration, 1.9, delta=0.05)
            self.assertEqual((media.width, media.height), (320, 180))
            seq = list(colors(dst))
            self.assertEqual([seq[0], seq[25], seq[-1]], [2, 1, 0])

    def test_long_static_take_and_corrupt_input(self):
        plain = sample(self.folder / "wide.mp4", [((30, 60, 90), 81)], (768, 432), 10)
        faces = Faces()
        info = engine.analyze(plain, self.folder, "v3", faces, quiet)
        self.assertEqual([s["cut"] for s in info["shots"]], ["start", "interval"])
        self.assertLessEqual(max(faces.calls[0][0]), 640)
        self.assertAlmostEqual(info["duration"], 8.1, places=2)
        malformed = self.folder / "bad.mp4"
        malformed.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            engine.analyze(malformed, self.folder, "v4", None, quiet)
        with self.assertRaises(ValueError):
            engine.analyze(plain, self.folder, "../escape", None, quiet)
        with self.assertRaises(ValueError):
            engine.export_video([], self.folder / "empty.mp4", quiet)
        with self.assertRaises(ValueError):
            engine.export_video([dict(source=plain, start=1, end=0)], self.folder / "bad.mp4", quiet)


if __name__ == "__main__":
    unittest.main()
