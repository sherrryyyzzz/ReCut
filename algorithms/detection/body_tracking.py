"""Single-shot body tracking. Only observed boxes reach the editing pipeline.

The detector sees the whole frame. Optical flow follows the torso, where arm
and leg articulation is less disruptive. Lost tracks are kept briefly for
matching only. A time gap without visual support never produces predicted boxes.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .tracking import _advance, _seed
from . import uniform

_INTERVAL = .25             # seconds, whole-frame detection
_RETRY = .10                # weak texture or missing track
_SAMPLE = .75               # clean, unambiguous tracks need fewer embeddings
_MEMORY = 1.2               # seconds, never shared between shots
_INSET = np.array([.14, .09])
_FRACTION = np.array([.72, .57])


def _clip(box):
    box = np.asarray(box, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all():
        return None
    lo = np.maximum(0., box[:2])
    wh = np.minimum(1., box[:2] + box[2:]) - lo
    return np.concatenate((lo, wh)) if min(wh) > 1.e-5 else None


def _unit(vector):
    if vector is None:
        return None
    v = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(v)
    return v / norm if np.isfinite(norm) and norm > 1.e-8 else None


def _center(box):
    return box[:2] + .5 * box[2:]


def _overlaps(a, b):
    lo = np.maximum(a[:2], b[:2])
    hi = np.minimum(a[:2] + a[2:], b[:2] + b[2:])
    area = np.maximum(0., hi - lo).prod()
    aa, bb = a[2:].prod(), b[2:].prod()
    return area / (aa + bb - area), area / min(aa, bb)


@dataclass
class _Body:
    box: np.ndarray
    time: float
    score: float
    velocity: np.ndarray
    feature: np.ndarray | None = None
    sampled: float = -math.inf
    missed: bool = False
    outfit: uniform.Outfit | None = None
    twin: bool = False

    def predict(self, t):
        box = self.box.copy()
        box[:2] += self.velocity * min(.4, t - self.time)
        return box

    def observe(self, box, t):
        delta = (_center(box) - _center(self.box)) / max(t - self.time, .025)
        self.velocity = .6 * self.velocity + .4 * delta
        self.box, self.time, self.missed = box, t, False


def _affinity(body, box, predicted, has_flow, vector, t):
    """Reject a weak geometric or appearance association before resolving ties."""
    extent = .5 * (box[2:] + predicted[2:])
    distance = np.linalg.norm((_center(box) - _center(predicted)) / extent)
    if distance > min(3., 1.3 + 2.5 * (t - body.time)) or (
            np.minimum(box[2:], predicted[2:]) / extent).min() < .60:
        return 0.
    iou, _ = _overlaps(box, predicted)
    spatial = .68 * iou + .32 * max(0., 1 - distance / 1.4)
    cosine = (float(body.feature @ vector)
              if body.feature is not None and vector is not None else None)
    if body.missed or t - body.time > .35:
        # Neither the last location nor velocity alone can revive a missing ID.
        if cosine is None or cosine < .74:
            return 0.
        # People can swap sides behind an obstruction. A stale location
        # must not outvote a clear visual match on the opposite side.
        return .95 * cosine + .05 * spatial - .10
    if cosine is None:
        return spatial if iou >= (.35 if has_flow else .60) else 0.
    if cosine < .44 or (cosine < .68 and iou < .35):
        return 0.
    return .68 * cosine + .32 * spatial


def _winner(scores):
    if len(scores) == 0:
        return None
    best = int(scores.argmax())
    if scores[best] <= 0 or np.count_nonzero(scores >= scores[best] - .055) > 1:
        return None
    return best


class BodyTracker:
    """A local b1/b2/... namespace for one shot.

    The model supplies normalized xywh detections and appearance vectors.
    'detected' and 'embeddings' describe this frame only. Overlapped crops
    can help disambiguate motion but are not exported as identity samples.
    'scores' reports the last detector confidence for each visible track.
    """

    def __init__(self, models):
        self._models = models
        self._counter = 0
        self._pool: dict[str, _Body] = {}
        self._flow = {}
        self._whole: set[str] = set()
        self._prev = None
        self._time = self._last = self._next = -math.inf
        self.detected: set[str] = set()
        self.embeddings: dict[str, np.ndarray] = {}
        self.scores: dict[str, float] = {}
        self.outfits: dict[str, uniform.Outfit] = {}

    def _associate(self, frame, t, moved, boxes):
        ids = list(self._pool)
        predicted = [moved[key] if key in moved else self._pool[key].predict(t)
                     for key in ids]
        crowded = set()
        for i, box in enumerate(boxes):
            for j in range(i):
                if _overlaps(box, boxes[j])[1] > .30:
                    crowded.update((i, j))
        features, details = {}, {}
        scores = np.zeros((len(boxes), len(ids)))
        for i, box in enumerate(boxes):
            if i not in crowded:
                details[i] = uniform.sample(frame, box)
            # Reuse a recent descriptor only for unique, well-supported motion.
            nearby = [ids[j] for j, other in enumerate(predicted)
                      if _overlaps(other, box)[0] > .25]
            if (i in crowded or len(nearby) != 1 or nearby[0] not in moved
                    or _overlaps(moved[nearby[0]], box)[0] < .60
                    or t - self._pool[nearby[0]].sampled >= _SAMPLE - 1.e-6):
                features[i] = _unit(self._models.embed(frame, box.tolist()))
            for j, key in enumerate(ids):
                prior = self._pool[key]
                affinity = _affinity(prior, box, predicted[j], key in moved, features.get(i), t)
                if not affinity:
                    continue
                interrupted = prior.missed or t - prior.time > .35
                if interrupted and prior.twin:
                    # A lookalike could have emerged from behind the occluder.
                    # Start a new track for later face/cross-view review.
                    continue
                if prior.twin and i in crowded and key not in moved:
                    # Two uniforms overlap and optical support is gone.
                    # Location alone can swap IDs while people pass.
                    continue
                if (interrupted or prior.twin) and uniform.compare(prior.outfit, details.get(i)).conflict:
                    continue
                scores[i, j] = affinity
        # Clear mutual winners only. Ambiguous detections keep their own
        # track instead of attaching an old ID to the wrong person's body.
        matches = {}
        for i, row in enumerate(scores):
            j = _winner(row)
            if j is not None and _winner(scores[:, j]) == i:
                matches[i] = ids[j]
        for key in ids:
            self._pool[key].missed = True
        visible = []
        for i, box in enumerate(boxes):
            if i in matches:
                key = matches[i]
                body = self._pool[key]
                body.observe(box, t)
            else:
                self._counter += 1
                key = f"b{self._counter}"
                body = self._pool[key] = _Body(box, t, 0., np.zeros(2))
                if i not in features:
                    features[i] = _unit(self._models.embed(frame, box.tolist()))
            vec = features.get(i)
            if details.get(i) is not None:
                body.outfit = self.outfits[key] = details[i]
            if vec is not None and i not in crowded:
                self.embeddings[key] = vec
                body.feature = vec if body.feature is None else _unit(.75 * body.feature + .25 * vec)
                body.sampled = t
            for other in visible:
                if (other.feature is not None and body.feature is not None
                        and float(body.feature @ other.feature) >= .86
                        and uniform.compare(other.outfit, body.outfit).similar_top):
                    body.twin = other.twin = True
            visible.append(body)
            yield key, body

    def step(self, frame_bgr, t: float) -> dict[str, list[float]]:
        self.detected, self.embeddings, self.scores, self.outfits = set(), {}, {}, {}
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        dims = np.array(gray.shape[::-1], dtype=float)
        if self._prev is None or gray.shape != self._prev.shape or t <= self._time:
            self._pool.clear()
            self._flow = {}
            self._last = self._next = -math.inf
        self._pool = {k: v for k, v in self._pool.items() if t - v.time <= _MEMORY}
        moved = {}
        previous = len(self._flow)
        if self._flow and t - self._time <= _INTERVAL:
            self._flow = _advance(self._flow, self._prev, gray)
            for key, flow in self._flow.items():
                if key in self._whole:
                    origin, size = flow.box.reshape(2, 2)
                else:
                    size = flow.box[2:] / _FRACTION
                    origin = flow.box[:2] - size * _INSET
                box = _clip(np.concatenate((origin / dims, size / dims)))
                if box is not None:
                    moved[key] = box
        else:
            self._flow = {}
        self._prev, self._time = gray, t
        lost = len(moved) < previous
        if lost:
            self._next = min(self._next, self._last + _RETRY)
        if t + 1.e-6 >= self._next:
            boxes, confidences = [], []
            for raw, score in self._models.detect(frame_bgr):
                box = _clip(raw)
                if box is not None and math.isfinite(score):
                    boxes.append(box)
                    confidences.append(float(score))
            self._flow = {}
            self._whole.clear()
            for i, (key, body) in enumerate(self._associate(frame_bgr, t, moved, boxes)):
                body.score = confidences[i]
                self.detected.add(key)
                self.scores[key] = body.score
                xy = (body.box[:2] + body.box[2:] * _INSET) * dims
                size = body.box[2:] * _FRACTION * dims
                flow = _seed(gray, np.concatenate((xy, size)))
                if flow is None:
                    # Featureless shirts can still have a textured head or legs.
                    flow = _seed(gray, body.box * np.tile(dims, 2))
                    if flow is not None:
                        self._whole.add(key)
                if flow is not None:
                    self._flow[key] = flow
            retry = len(self._pool) > len(self._flow)
            self._last, self._next = t, t + (_RETRY if retry else _INTERVAL)
        else:
            for key, box in moved.items():
                body = self._pool[key]
                body.observe(box, t)
                self.scores[key] = body.score
        return {k: self._pool[k].box.round(6).tolist() for k in self.scores}
