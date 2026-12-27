"""Ordered body analysis on tiny synthetic proxy frames, without loading models."""
import os
from pathlib import Path
import threading
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from algorithms.detection.reid import BodyIndex
from algorithms.video import engine


class _Capture:
    def __init__(self, count):
        self.count = count
        self.i = -1
        self.frame = np.empty((48, 80, 3), np.uint8)
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        self.i += 1
        if self.i == self.count:
            return False, None
        self.frame.fill(self.i)  # Deliberately reuse the same decoder buffer.
        return True, self.frame

    def get(self, key):
        return {cv2.CAP_PROP_FRAME_COUNT: self.count, cv2.CAP_PROP_FPS: 10,
                cv2.CAP_PROP_POS_MSEC: self.i * 100}[key]

    def release(self):
        self.released = True


class _Faces:
    def add(self, frame, t):
        self.last_boxes = {"p1": [.20, .10, .10, .18]}
        return ["p1"]


class BodyPipeline(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, RECUT_SERIAL_SCAN="0")
        env.start()
        self.addCleanup(env.stop)

    def index(self):
        models = Mock()
        models.detect.return_value = [([.1, .05, .45, .90], .9)]
        models.embed.return_value = np.array([1., 0.], np.float32)
        with patch.object(Path, "mkdir"):
            return BodyIndex(engine.ROOT, models)

    def scan(self, index, progress=lambda *_: None):
        cap = _Capture(25)
        window = dict(origin="a", start=0., end=1.6, sync={})
        self.addCleanup(self.assert_released, cap)
        with patch.object(cv2, "VideoCapture", return_value=cap), \
                patch.object(engine, "_cut", lambda _, s: int(s[0][0, 0, 0]) in (7, 20)), \
                patch.object(Path, "write_bytes"):
            shots = engine._scan(Path("demo"), engine.ROOT, "v", _Faces(), progress,
                                 windows=[window], bodies=index)
            doc = dict(people=[{"id": "p1"}], shots=shots)
            self.assertTrue(all(any(t.shot is s for s in shots) for t in index.tracks))
            index.finish(doc)
            return doc

    def assert_released(self, cap):
        self.assertTrue(cap.released)

    def test_matches_serial_across_internal_cut_window_end_and_hard_cut(self):
        with patch.dict(os.environ, RECUT_SERIAL_SCAN="1"):
            serial = self.scan(self.index())
        index = self.index()
        observe = index.observe
        calls, workers = [], set()

        def record(shot, frame, stamp, boxes, detected, reset):
            self.assertNotIn("end", shot)
            workers.add(threading.current_thread())
            calls.append((int(frame[0, 0, 0]), stamp, reset))
            observe(shot, frame, stamp, boxes, detected, reset)

        index.observe = record
        result = self.scan(index)
        self.assertEqual(result, serial)
        self.assertEqual(calls, [(i, i / 10, i in (0, 7, 16, 20)) for i in range(25)])
        self.assertEqual([s["tracking"]["body_direct"] for s in result["shots"]], [16, 4, 5])
        worker, = workers
        self.assertIsNot(worker, threading.current_thread())
        self.assertFalse(worker.is_alive())

    def test_bound_and_snapshot_while_first_observation_is_blocked(self):
        index = self.index()
        body = engine._BodyPipeline(index)
        resume = threading.Event()
        calls = []

        def record(shot, frame, stamp, boxes, detected, reset):
            self.assertTrue(resume.wait(5))
            calls.append((int(frame[0, 0, 0]), boxes["p"][0], set(detected)))

        index.observe = record
        body.start(_Faces())
        frame, boxes, detected = np.zeros((3, 3, 3), np.uint8), {"p": [0]}, set()

        def submit(i):
            frame.fill(i)
            boxes["p"][0] = i
            detected.clear()
            detected.add(i)
            body.observe({}, frame, i, boxes, detected, False)

        try:
            for i in range(body.LIMIT - 1):
                submit(i)
            first = body._tasks[0]
            wait = first.result

            def unblock():
                resume.set()
                return wait(timeout=5)

            with patch.object(first, "result", side_effect=unblock) as blocked:
                submit(body.LIMIT - 1)
                blocked.assert_called_once()
            body.drain()
            self.assertEqual(calls, [(i, i, {i}) for i in range(body.LIMIT)])
        finally:
            resume.set()
            body.close()

    def test_worker_failure_stops_queue_and_is_not_replayed(self):
        index = self.index()
        index.observe = Mock(side_effect=RuntimeError("failed inference"))
        with self.assertRaisesRegex(RuntimeError, "failed inference"):
            self.scan(index)
        index.observe.assert_called_once()

    def test_interrupted_progress_waits_for_active_worker(self):
        index = self.index()
        body = engine._BodyPipeline(index)
        active, finished = threading.Event(), threading.Event()

        def wait(*args):
            active.set()
            if body._stop.wait(5):
                finished.set()

        def interrupt(*args):
            self.assertTrue(active.wait(5))
            raise InterruptedError("cancel")

        index.observe = wait
        with patch.object(engine, "_BodyPipeline", return_value=body), \
                self.assertRaisesRegex(InterruptedError, "cancel"):
            self.scan(index, interrupt)
        self.assertTrue(finished.is_set())

    def test_unavailable_thread_falls_back_before_first_model_call(self):
        with patch.dict(os.environ, RECUT_SERIAL_SCAN="1"):
            serial = self.scan(self.index())
        with patch.object(engine, "ThreadPoolExecutor") as factory:
            factory.return_value.submit.side_effect = RuntimeError("thread unavailable")
            self.assertEqual(self.scan(self.index()), serial)
            factory.return_value.shutdown.assert_called_once_with(wait=True, cancel_futures=True)

    def test_no_face_index_or_custom_body_observer_remains_synchronous(self):
        for index, faces in ((self.index(), None), (Mock(spec=BodyIndex), _Faces())):
            body = engine._BodyPipeline(index)
            with patch.object(engine, "ThreadPoolExecutor") as factory:
                body.start(faces)
                factory.assert_not_called()
            body.close()
