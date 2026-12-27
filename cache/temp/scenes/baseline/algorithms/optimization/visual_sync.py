"""Conservative offset estimation for short, silent, constant-speed recordings.

alt_time = main_time + offset. Timestamps are local to each video, in seconds.
8 samples/s, each 21 bytes of statistics, no image, face or audio samples.
Two hypotheses compete: correlated regional changes (similar viewpoint), or
distinctive bursts of motion shared by cameras with different viewpoints.
Static, periodic or weak evidence is not enough to announce synchronisation.
A positive result is a timing hint, not a claim that two events are identical.
"""

import base64
import math

import cv2
import numpy as np


_HZ = 8
_DIM = 21
_MIN = 16  # two seconds


class VisualSampler:
    """Stream proxy frames in timestamp order. Only the previous tiny frame is held."""

    def __init__(self):
        self._start = None
        self._previous = None
        self._rows = bytearray()
        self._gap = False

    def add(self, frame_bgr, t):
        if self._gap or not math.isfinite(t):
            return
        if self._start is None:
            self._start = float(t)
        slot = math.floor((t - self._start) * _HZ + 1e-6)
        missing = slot - len(self._rows) // _DIM
        if missing < 0:
            return
        # Gaps above one second are discontinuities, not sustained motion.
        if missing >= _HZ:
            self._gap = True
            return
        if missing:
            hold = bytes([0, 0, 0, 128, 128]) + self._rows[-_DIM+5:]
            self._rows.extend(hold * missing)
        small = cv2.resize(frame_bgr, (64, 36), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        layout = cv2.resize(gray, (4, 3), interpolation=cv2.INTER_AREA)
        # Temporal profiles use both change amplitude and spatial support.
        if self._previous is None:
            motion = [0, 0, 0, 128, 128]
        else:
            delta = cv2.absdiff(small, self._previous).max(axis=2)
            changed = cv2.subtract(delta, 4)
            moments = cv2.moments(changed)
            mass = moments["m00"]
            motion = [
                44 * math.log1p(cv2.norm(changed) / 48),
                63 * math.sqrt(mass / changed.size),
                255 * math.sqrt(cv2.countNonZero(cv2.compare(changed, 10, cv2.CMP_GT)) / changed.size),
                4 * moments["m10"] / mass if mass else 128,
                7 * moments["m01"] / mass if mass else 128,
            ]
        self._previous = small
        values = motion + list(cv2.mean(small)[:3]) + [gray.std()]
        self._rows.extend(min(255, round(x)) for x in values)
        self._rows.extend(layout.tobytes())

    def signature(self):
        return {
            "v": 1, "hz": _HZ, "t0": round(self._start or 0., 6),
            "data": "" if self._gap else base64.b64encode(self._rows).decode("ascii"),
        }


def _decode(sig):
    if not isinstance(sig, dict) or sig.get("v") != 1 or sig.get("hz") != _HZ:
        return None
    try:
        data = base64.b64decode(sig["data"], validate=True)
        start = float(sig["t0"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if len(data) % _DIM or len(data) < _MIN * _DIM or not math.isfinite(start):
        return None
    return start, np.frombuffer(data, dtype=np.uint8).reshape(-1, _DIM).astype(float)


def _signals(data):
    """Keep activity onsets, moving region location, palette and spatial layout separate."""
    data = data.copy()
    data[0, :5] = data[1, :5]  # no prior frame at the beginning of either sequence
    layout = data[:, 9:]
    layout -= layout.mean(axis=1, keepdims=True)
    a = np.pad(data, ((1, 1), (0, 0)), mode="edge")
    s = .2 * a[:-2] + .6 * data + .2 * a[2:]
    grad = .5 * (a[2:] - a[:-2])
    return [s[:, :3], grad[:, :3], s[:, 3:5], s[:, 5:9], s[:, 9:], grad[:, 5:]]


def _correlate(a, b, ia, ib, lengths, lags, floor):
    """Locally centered normalized multichannel correlation over each overlap."""
    nfft = 1 << (len(a) + len(b) - 2).bit_length()
    product = np.fft.rfft(a[::-1], nfft, axis=0) * np.fft.rfft(b, nfft, axis=0)
    dot = np.fft.irfft(product.sum(axis=1), nfft)[lags + len(a) - 1]
    def moments(data, start):
        prefix = np.zeros((len(data) + 1, data.shape[1] + 1))
        prefix[1:, :-1] = data.cumsum(axis=0)
        prefix[1:, -1] = np.sum(data * data, axis=1).cumsum()
        sums = prefix[start + lengths] - prefix[start]
        center = sums[:, :-1] / lengths[:, None]
        var = sums[:, -1] / lengths - np.sum(center * center, axis=1)
        return center, np.maximum(0, var)
    ca, va = moments(a, ia)
    cb, vb = moments(b, ib)
    covariance = dot / lengths - (ca * cb).sum(axis=1)
    valid = np.minimum(va, vb) >= floor * floor
    score = covariance / np.sqrt(np.maximum(va * vb, 1e-8))
    return np.where(valid, np.clip(score, -1, 1), 0.), valid


def _activity_ok(motion):
    """Require movement in several time spans, not just a single cut or flash."""
    active = motion[:, 0] > 44 * math.log1p(1.7)
    chunks = np.array_split(active, 4)
    return active.sum() >= 5 and sum(part.any() for part in chunks) >= 3


def _corroborate(am, ab, motion_only):
    """Check that a matching edit rhythm alone did not cause a false peak.

    Ignore near-global jumps and the samples on both sides of each. For views
    sharing little spatial structure require the *remaining* activity traces
    to agree, even if one cut accounts for most of the original correlation.
    """
    cuts = np.maximum(am[:, 2], ab[:, 2]) > 226  # over ~79% pixels changed
    if not motion_only and not cuts[2:-1].any():
        return True
    keep = ~(cuts[:-2] | cuts[1:-1] | cuts[2:])
    keep[0] = False
    if keep.sum() < 8:
        return not motion_only
    a, b = _signals(am), _signals(ab)
    def agreement(i):
        x, y = a[i][1:-1][keep], b[i][1:-1][keep]
        x -= x.mean(axis=0)
        y -= y.mean(axis=0)
        denom = math.sqrt(np.sum(x*x) * np.sum(y*y))
        return np.sum(x*y) / denom if denom > 1 else 0.
    if motion_only:
        return agreement(0) > .67 and agreement(1) > .40
    return (agreement(0) > .47 and agreement(1) > .24) or agreement(5) > .42


def _match(main_sig, alt_sig, start, end):
    m, b = _decode(main_sig), _decode(alt_sig)
    if m is None or b is None:
        return None
    m0, main = m
    b0, alt = b
    if start is not None:
        if not (math.isfinite(start) and math.isfinite(end) and end > start):
            return None
        i = max(0, math.ceil((start - m0) * _HZ - 1e-6))
        j = max(0, math.ceil((end - m0) * _HZ - 1e-6))
        main = main[i:j]
        m0 += i / _HZ
    short = min(len(main), len(alt))
    if short < _MIN:
        return None

    # Short windows require most of the shorter clip. Longer ones can have
    # partial overlap. Keep shorter lags for detecting ambiguous repetitions.
    minimum = max(_MIN, min(10 * _HZ, math.ceil(.6 * short)))
    guard = max(10, min(minimum, math.ceil(.4 * short)))
    lags = np.arange(guard - len(main), len(alt) - guard + 1)
    ia, ib = np.maximum(-lags, 0), np.maximum(lags, 0)
    length = np.minimum(len(main) - ia, len(alt) - ib)
    signals = zip(_signals(main), _signals(alt), (4., 2., 6., 1.2, 2., 1.))
    # A motion measurement spans two frames. Smoothing and centered temporal
    # differences need one more sample on either side. Ignore only those
    # comparisons that would leak material outside this particular overlap.
    metrics = [_correlate(a[2:-1], b[2:-1], ia, ib, length - 3, lags, floor) for a, b, floor in signals]
    strengths, valid = (np.stack(values) for values in zip(*metrics))
    motion, onset, location, palette, layout, delta = strengths
    weights = np.array([.22, .13, .12, .11, .24, .18])[:, None]
    near = (strengths * weights).sum(axis=0) / np.maximum((weights * valid).sum(axis=0), .2)
    # A different view can invert left/right and change the background.
    # Demand shared motion intensity AND timing of onsets over a longer span.
    cross = .62 * motion + .38 * onset
    cross = np.where((length >= 4 * _HZ) & (motion > .72) & (onset > .50), .94 * cross, 0.)
    profile = np.maximum(near, cross)
    # Favor coverage only for peak selection. It must not suppress a competing
    # periodic match when measuring uniqueness.
    rank = np.where(length >= minimum, profile + .045 * length / short, -1.)
    peak = int(rank.argmax())
    best, lag, count = float(profile[peak]), int(lags[peak]), int(length[peak])
    if best < .6 or valid[:, peak].sum() < 2:
        return None
    am = main[ia[peak]:ia[peak] + count]
    ab = alt[ib[peak]:ib[peak] + count]
    if not _activity_ok(am) or not _activity_ok(ab):
        return None
    rival = np.abs(lags - lag) >= 4
    second = max(0., float(profile[rival].max(initial=0)))
    margin = best - second
    if margin < .045:
        return None
    # A slow pan or a single smooth monotonic fade should not be authenticated
    # by a high correlation of the long-term trajectory alone.
    distinctive = (onset[peak] > .44 and motion[peak] > .64) or delta[peak] > .59
    motion_only = cross[peak] > near[peak]
    if not distinctive or not _corroborate(am, ab, motion_only):
        return None
    reliable = best >= (.81 if count < 4 * _HZ else .74) and margin >= .085
    return {
        "offset": round(b0 - m0 + lag / _HZ, 5),
        "score": round(100 * best), "reliable": bool(reliable), "method": "visual",
        "margin": round(margin, 4), "overlap": round(count / _HZ, 5),
        "overlap_start": round(m0 + int(ia[peak]) / _HZ, 5),
        "overlap_end": round(m0 + (int(ia[peak]) + count) / _HZ, 5),
        "evidence": "motion" if motion_only else "appearance",
    }


def align_visual(main_sig, alt_sig):
    """Return the strongest unambiguous constant offset, or None."""
    return _match(main_sig, alt_sig, None, None)


def match_window(main_sig, alt_sig, start, end):
    """Search the entire alternate for the main interval [start, end)."""
    return _match(main_sig, alt_sig, start, end)
