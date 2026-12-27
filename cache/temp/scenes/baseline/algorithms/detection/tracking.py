"""Shot-local, CPU-only face tracking. All motion state dies with the shot."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math

import cv2
import numpy as np

from .faces import FaceIndex


_DETECT_INTERVAL = .20
_RETRY_INTERVAL = .075
_MAX_UNCONFIRMED = 1.40
_MIN_POINTS = 5
_LK = dict(winSize=(15, 15), maxLevel=2,
           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 16, .03))


@dataclass
class _Track:
    box: np.ndarray       # Current pixel coordinates (x, y, w, h)
    points: np.ndarray    # Interior corners that survived every step since detection
    reference: np.ndarray # Appearance at last model confirmation


def _patch(gray: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    x, y, w, h = map(float, box)
    roi = cv2.getRectSubPix(gray, (round(.8*w), round(.8*h)), (x + w/2, y + h/2))
    patch = cv2.resize(roi, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    patch -= patch.mean()
    norm = float(np.linalg.norm(patch))
    return patch / norm if norm > 24 * 4 else None


def _seed(gray: np.ndarray, box: np.ndarray) -> _Track | None:
    x, y, w, h = box
    if min(w, h) < 14:
        return None
    left, top = round(x + .08*w), round(y + .08*h)
    roi = gray[top:round(y + .92*h), left:round(x + .92*w)]
    corners = cv2.goodFeaturesToTrack(roi, maxCorners=32, qualityLevel=.02,
                                      minDistance=max(2., min(w, h)*.065), blockSize=3)
    if corners is None or len(corners) < _MIN_POINTS:
        return None
    reference = _patch(gray, box)
    if reference is None:
        return None
    points = corners.reshape(-1, 2)
    points += (left, top)
    return _Track(box, points, reference)


def _fit(track: _Track, gray: np.ndarray, points: np.ndarray,
         valid: np.ndarray) -> _Track | None:
    """Require coherent support across the face, rejecting jumps and occlusions."""
    minimum = max(_MIN_POINTS, math.ceil(len(points) * .55))
    if valid.sum() < minimum:
        return None
    src, dst = track.points[valid], points[valid]
    matrix, mask = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.7,
        maxIters=40, confidence=.98, refineIters=4)
    if matrix is None or mask.sum() < minimum or not np.isfinite(matrix).all():
        return None
    inliers = mask.ravel().astype(bool)
    size = track.box[2:]
    if np.any(np.ptp(src[inliers], axis=0) < .2 * size):
        return None
    scale = math.hypot(*matrix[:, 0])
    if not .84 <= scale <= 1.19 or matrix[0, 0] < .95 * scale:
        return None
    center = track.box[:2] + size * .5
    moved = matrix[:, :2] @ center + matrix[:, 2]
    if np.linalg.norm(moved - center) > .5 * max(size) + 3:
        return None
    size = scale * size
    origin = moved - size * .5
    if min(size) < 12 or min(origin) < 0 or np.any(origin + size > gray.shape[::-1]):
        return None
    box = np.concatenate([origin, size])
    patch = _patch(gray, box)
    if patch is None or float((patch * track.reference).sum()) < .55:
        return None
    return _Track(box, dst[inliers], track.reference)


def _advance(tracks: dict[str, _Track], prev: np.ndarray,
             gray: np.ndarray) -> dict[str, _Track]:
    # Batch all identities so OpenCV builds just one pyramid pair per direction.
    src = np.concatenate([track.points for track in tracks.values()])
    dst, forward, error = cv2.calcOpticalFlowPyrLK(prev, gray, src, None, **_LK)
    if dst is None:
        return {}
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, prev, dst, None, **_LK)
    if back is None:
        return {}
    valid = ((forward.ravel() == 1) & (reverse.ravel() == 1) &
             (error.ravel() < 32.) & (np.linalg.norm(src - back, axis=1) <= 1.5))
    proposed = {}
    start = 0
    for pid, track in tracks.items():
        end = start + len(track.points)
        moved = _fit(track, gray, dst[start:end], valid[start:end])
        if moved is not None:
            proposed[pid] = moved
        start = end

    # When two boxes collide, geometry no longer establishes which face is which.
    ambiguous = set()
    for a, b in combinations(proposed, 2):
        xy, wh = proposed[a].box.reshape(2, 2)
        other, size = proposed[b].box.reshape(2, 2)
        overlap = np.minimum(xy + wh, other + size) - np.maximum(xy, other)
        if np.maximum(overlap, 0).prod() > .30 * min(wh.prod(), size.prod()):
            ambiguous.update((a, b))
    return {pid: track for pid, track in proposed.items() if pid not in ambiguous}


class PersonTracker:
    """One tracker per shot, sharing only FaceIndex between shots.

    Call step on every BGR proxy frame with a shot-relative timestamp in seconds.
    The result contains supported normalized [x,y,w,h] boxes. A fresh detected
    set distinguishes model observations on this frame from optical updates.
    """

    def __init__(self, face_index: FaceIndex):
        self._index = face_index
        self._tracks: dict[str, _Track] = {}
        self._prev: np.ndarray | None = None
        self._time = -math.inf
        self._next_detection = -math.inf
        self._confirmed: dict[str, float] = {}
        self._pose: dict[str, np.ndarray] = {}
        self.detected: set[str] = set()

    def step(self, frame_bgr: np.ndarray, t: float) -> dict[str, list[float]]:
        self.detected = set()
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        pixels = np.array(gray.shape[::-1] * 2, dtype=float)
        if (self._prev is None or self._prev.shape != gray.shape or
                not 0 < t - self._time <= _DETECT_INTERVAL):
            self._tracks = {}
            self._confirmed = {}
            self._pose = {}
            self._next_detection = t
        elif self._tracks:
            moved = _advance(self._tracks, self._prev, gray)
            if len(moved) != len(self._tracks):
                self._next_detection = t
            self._tracks = moved
        self._prev, self._time = gray, t
        boxes = {pid: (track.box / pixels).round(6).tolist()
                 for pid, track in self._tracks.items()}
        if t + 1e-6 < self._next_detection:
            return boxes

        # A model miss always drops the track. When the model still sees a
        # poorly posed face exactly on a supported flow path, that path can
        # continue briefly without turning the uncertain face into a new ID.
        held = {}
        if boxes and isinstance(self._index, FaceIndex):
            eligible = {p: self._pose.get(p) for p in boxes
                        if t - self._confirmed.get(p, -math.inf) <= _MAX_UNCONFIRMED}
            ids = self._index.add(frame_bgr, t, predicted=boxes, eligible=eligible)
            held = self._index.flow_only
        else:
            ids = self._index.add(frame_bgr, t)
        self.detected = set(ids)
        self._confirmed = {p: self._confirmed[p] for p in held}
        self._confirmed.update({p: t for p in ids})
        self._tracks = {pid: self._tracks[pid] for pid in held}
        boxes = {pid: boxes[pid] for pid in held}
        self._pose = {pid: feature for pid, (_, feature) in held.items()}
        for pid, (measured, _) in held.items():
            # Correct detector jitter conservatively. Retain the old support
            # unless the re-centered patch agrees with the propagated one.
            old = self._tracks[pid]
            center = .5 * (old.box + np.asarray(measured) * pixels)
            if min(center) < 0 or np.any(center[:2] + center[2:] > pixels[:2]):
                continue
            next_track = _seed(gray, center)
            if next_track is not None and np.sum(old.reference * next_track.reference) >= .60:
                self._tracks[pid] = next_track
                boxes[pid] = (center / pixels).round(6).tolist()
        for pid, box in self._index.last_boxes.items():
            if pid not in self.detected:
                continue
            boxes[pid] = list(box)
            track = _seed(gray, np.asarray(box) * pixels)
            if track is not None:
                self._tracks[pid] = track
        # Sparse, featureless faces need more frequent model observations.
        retry = len(self._tracks) < len(self.detected) + len(held)
        self._next_detection = t + (_RETRY_INTERVAL if retry else _DETECT_INTERVAL)
        return boxes
