"""In-memory proxy frames for the local mask editor's video seek fallback."""
from functools import lru_cache
import math
import re
import stat
import threading
import time

import cv2

from backend import projects
from algorithms.optimization.mosaic import editable
from configs.local import PROJECTS


_gate = threading.Lock()
_reader = None
_UNAVAILABLE = "无法读取该镜头的预览画面"


@lru_cache(maxsize=4)
def _index(pid, modified):
    # Only immutable source coordinates. Avoid parsing all face and body tracks
    # on every seek. A database update invalidates the small index.
    doc = projects.get(pid)
    videos = {(v["id"], v["role"]): v["proxy"] for v in doc["videos"]}
    return {s["id"]: (videos[s["video"],s["role"]], s["start"], s["end"])
            for s in doc["shots"] if editable(s) and (s["video"],s["role"]) in videos}


def _proxy(pid, name):
    if (not re.fullmatch(r"demo|edge|sync|[0-9a-f]{16}", pid)
            or not isinstance(name, str) or not re.fullmatch(r"proxy/[A-Za-z0-9_-]+\.mp4", name)):
        raise ValueError(_UNAVAILABLE)
    path = PROJECTS / pid / name
    try:
        info = path.lstat()
        if (path.resolve(strict=True) != path or not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1 or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError(_UNAVAILABLE)
    except (OSError, RuntimeError):
        raise ValueError(_UNAVAILABLE) from None
    return path, info.st_ino, info.st_size, info.st_mtime_ns


class _Reader:
    """One decoder with a one-frame lookahead for variable frame rate video."""
    def __init__(self):
        self.cap = self.key = self.current = self.ahead = None
        self.until = 0

    def close(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = self.key = self.current = self.ahead = None

    def _read(self):
        ok, frame = self.cap.read()
        if ok:
            stamp = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not math.isfinite(stamp):
                raise ValueError(_UNAVAILABLE)
            return round(stamp, 6), frame

    def frame(self, key, start, end, at):
        if key != self.key:
            self.close()
            self.cap = cv2.VideoCapture(str(key[0]), cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_N_THREADS, 2, cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 1500,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1500])
            if not self.cap.isOpened():
                raise ValueError(_UNAVAILABLE)
            self.key = key
        # Shot intervals are half-open. At the end of the slider, never
        # display the first frame of the next cut.
        target = min(round(start + at, 6), end - .000001)
        if self.current is None or not 0 <= target - self.current[0] <= .5:
            self.current = None
            fps = self.cap.get(cv2.CAP_PROP_FPS)
            if not 0 < fps <= 240:
                raise ValueError(_UNAVAILABLE)
            # OpenCV rounds seeks to the nearest frame. Seek a little earlier
            # and then select by actual decoded timestamps.
            for lead in (1 / fps, .5):
                self.cap.set(cv2.CAP_PROP_POS_MSEC, max(0, target - lead) * 1000)
                self.ahead = self._read()
                if self.ahead is not None and self.ahead[0] <= target:
                    break
        for _ in range(128):
            if self.ahead is None or self.ahead[0] > target:
                break
            self.current, self.ahead = self.ahead, self._read()
        else:
            raise ValueError(_UNAVAILABLE)
        if self.current is None or not start <= self.current[0] < end:
            raise ValueError(_UNAVAILABLE)
        return self.current[1]


def _release_idle():
    global _reader
    with _gate:
        delay = _reader.until - time.monotonic()
        if delay <= 0:
            _reader.close()
            _reader = None
        else:
            _schedule(delay)


def _schedule(delay):
    timer = threading.Timer(delay, _release_idle)
    timer.daemon = True
    timer.start()


def jpeg(pid, sid, at):
    """Bound active decoders and response size. Never write a preview to disk."""
    global _reader
    if not _gate.acquire(timeout=.025):
        raise BlockingIOError
    try:
        name, start, end = _index(pid, projects.DB.stat().st_mtime_ns)[sid]
        if not (0 <= start < end and math.isfinite(end) and 0 <= at <= end - start + 1e-7):
            raise ValueError("预览时间超出镜头范围")
        key = _proxy(pid, name)
        if _reader is None:
            _reader = _Reader()
            _schedule(2)
        _reader.until = time.monotonic() + 2
        frame = _reader.frame(key, start, end, at)
        scale = min(1, 640 / max(frame.shape[:2]))
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 84])
        if not ok or data.nbytes > 512 * 1024:
            raise ValueError(_UNAVAILABLE)
        return data.tobytes()
    except cv2.error:
        _reader.close()
        raise ValueError(_UNAVAILABLE) from None
    finally:
        _gate.release()
