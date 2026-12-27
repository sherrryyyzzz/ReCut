"""Suggest a constant-zoom, moving crop for an opt-in, human-reviewed preview.

Coordinates are fractions of each frame dimension. The same retained fraction
on both axes preserves the source aspect ratio, including portrait videos.
Face tracks cannot establish that the whole body, voice or reflection is gone.
"""
from __future__ import annotations

from math import floor, isfinite

import numpy as np


_MIN_SIZE = .61                # zoom <= 1.64x
_MAX_GAP = .62                 # nominal sampling period is half a second
_MAX_PAN = .13                 # fraction of the frame per second


def _read_track(rows, duration: float, restricted: bool) -> np.ndarray | None:
    if not isinstance(rows, (list, tuple)) or not rows:
        return None
    a = np.asarray(rows, dtype=float)
    if a.ndim != 2 or a.shape[1] != 5 or not np.isfinite(a).all():
        return None
    t, x, y, w, h = a.T
    if (t[0] < 0 or t[-1] > duration + 1e-5 or np.any(np.diff(t) <= 0)
            or min(x.min(), y.min()) < 0 or min(w.min(), h.min()) <= 0
            or max((x + w).max(), (y + h).max()) > 1.00001):
        return None
    if restricted:
        if len(t) < 2 or t[0] > .12 or duration - t[-1] > .60:
            return None
        dt = np.diff(t)
        if dt.max() > _MAX_GAP or dt.min() < .01 or min(w.min(), h.min()) < .015:
            return None
        # A sudden center shift or scale change can indicate an ID switch.
        for pos, extent in ((x, w), (y, h)):
            jump = np.abs(np.diff(pos + extent / 2))
            if (np.any(jump > np.minimum(.12, .025 + .20 * dt))
                    or np.any(np.abs(np.diff(np.log(extent))) > .48)):
                return None
    return a


def _smooth(times, low, high, target):
    """Look ahead for constraints, then smooth without crossing a hard bound."""
    low, high = low.copy(), high.copy()
    max_step = np.diff(times) * _MAX_PAN
    for i in range(len(times) - 2, -1, -1):
        low[i] = max(low[i], low[i + 1] - max_step[i])
        high[i] = min(high[i], high[i + 1] + max_step[i])
    if np.any(low > high + 1e-8):
        return None
    preferred = np.convolve(np.pad(target, 1, mode="edge"), [.25, .5, .25], mode="valid")
    path = np.empty_like(times)
    for i in range(len(times)):
        if i:
            low[i] = max(low[i], path[i - 1] - max_step[i - 1])
            high[i] = min(high[i], path[i - 1] + max_step[i - 1])
        path[i] = max(low[i], min(preferred[i], high[i]))
    return path


def _bounds(track, times, left):
    """Minimum distance to remove from one side, mirrored for the right edge."""
    t, x, _, w, _ = track.T
    edge = x + w if left else 1 - x
    # Expand the visible face to approximate the head and upper body. Add
    # buffer for interpolation error, particularly on partially clipped faces.
    guard = edge + np.maximum(.05, .90 * w + .02)
    velocity = np.diff(guard) / np.diff(t)
    # Cover continuing inward motion across the unsampled start/end gaps.
    guard[0] += max(0., -velocity[0]) * t[0]
    guard[-1] += max(0., velocity[-1]) * (times[-1] - t[-1])
    return np.interp(times, t, guard)


def propose_crop(shot: dict, blocked: list[str]) -> dict | None:
    """Return an edge-crop proposal or None. Track timestamps are shot-relative.

    Each point is [seconds, normalized left, normalized top]. Interpolate
    between successive points, keeping size fixed. Side names the removed edge.
    """
    if not isinstance(shot, dict) or shot.get("exclude") or not blocked:
        return None
    try:
        duration = (float(shot["end"]) - float(shot.get("start", 0))
                    if "end" in shot else float(shot["duration"]))
        if not isfinite(duration) or duration <= 0:
            return None
        # Shot boundaries and FFmpeg paths share a microsecond clock. Collapse
        # subtraction noise before merging knots, especially end == last sample.
        duration = round(duration, 6)
        rows = shot["tracks"]
        if not isinstance(rows, dict) or not rows:
            return None
        # Manual labels alone provide no spatial evidence.
        people = set(shot.get("people", rows))
        restricted = people.intersection(blocked)
        # For new imports, any unsupported frame after first sighting breaks
        # the continuous evidence needed for an automatic crop suggestion.
        if restricted.intersection(shot.get("incomplete",{})):
            return None
        if not restricted or not people.issubset(rows):
            return None
        tracks = {p: _read_track(rows[p], duration, p in restricted) for p in people}
        if any(a is None for a in tracks.values()):
            return None
    except (KeyError, TypeError, ValueError, OverflowError):
        return None

    knots = np.concatenate(([0., duration], *(a[:, 0] for a in tracks.values())))
    times = np.unique(knots.clip(0., duration).round(6))
    left = tracks[next(iter(restricted))][0, 1] < .5
    lower = np.maximum.reduce([_bounds(tracks[p], times, left) for p in restricted])
    size = floor((1. - lower.max()) * 1000 + 1e-8) / 1000
    if size < _MIN_SIZE:  # also rejects any central or opposite-edge face
        return None
    margin = 1 - size
    upper = np.full_like(times, margin)
    bottom, top = np.zeros_like(times), np.full_like(times, margin)
    for p in people - restricted:
        # Protect every observed other face, including room above the forehead.
        t, x, y, w, h = tracks[p].T
        if not left:
            x = 1 - x - w
        idx = np.searchsorted(times, t.clip(0., duration).round(6))
        pad = .15 * w + .01
        lower[idx] = np.maximum(lower[idx], np.minimum(1., x + w + pad) - size)
        upper[idx] = np.minimum(upper[idx], np.maximum(0., x - pad))
        bottom[idx] = np.maximum(bottom[idx], np.minimum(1., y + h * 1.2) - size)
        top[idx] = np.minimum(top[idx], np.maximum(0., y - h * .35))

    d = _smooth(times, lower, upper, lower + .008)
    # Avoid unnecessary vertical motion when a single height works throughout.
    center = margin / 2
    if bottom.max() <= top.min():
        center = max(bottom.max(), min(center, top.min()))
    y = _smooth(times, bottom, top, np.full_like(times, center))
    if d is None or y is None:
        return None
    x = d if left else margin - d
    points = np.column_stack((times, x, y)).round(6).tolist()
    return {"size": size, "side": "left" if left else "right", "points": points}
