"""Local, constant-offset camera synchronization from spectral changes.

Quantized, time-varying band levels live only during import. PCM stays in a
pipe and a small working buffer. A high similarity alone is not a match:
the same offset needs support in distinct windows, without competing peaks.
"""
from __future__ import annotations

import base64
import subprocess
import zlib
from pathlib import Path

import numpy as np


_HZ = 25
_RATE = 8000
_HOP = _RATE // _HZ
_MAX_SECONDS = 3600
_MAX_FRAMES = _HZ * _MAX_SECONDS
_WINDOW = 40  # 1.6 s of independent evidence
_MIN_FRAMES = 3 * _WINDOW
_MIN_ACTIVE = 70
_EDGES = np.array([100, 200, 300, 425, 600, 850, 1175, 1600, 2200, 2900, 3800])
_BANDS = len(_EDGES) - 1
_BINS = np.rint(_EDGES * (2 * _HOP) / _RATE).astype(int)
_TAPER = np.hanning(2 * _HOP).astype(np.float32)
_POWER_SCALE = 2 / (len(_TAPER) * np.dot(_TAPER, _TAPER))


def _band_levels(raw):
    """80 ms Hann windows at a 40 ms hop, excluding rumble and the Nyquist edge."""
    values = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
    windows = np.lib.stride_tricks.sliding_window_view(values, len(_TAPER))[::_HOP]
    power = np.abs(np.fft.rfft(windows * _TAPER, axis=1)) ** 2
    bands = np.add.reduceat(power, _BINS, axis=1)[:, :-1] * _POWER_SCALE
    return (10 * np.log10(np.maximum(bands, 1e-8))).astype(np.float32)


def _signature_from_db(levels, duration=None):
    """Whiten slow changes in microphone gain and EQ, then quantize deviations."""
    levels = np.asarray(levels[:_MAX_FRAMES], dtype=np.float32)
    n = len(levels)
    if n < _MIN_FRAMES or levels.shape != (n, _BANDS) or not np.isfinite(levels).all():
        return None
    audible = levels.max(axis=1) > -74
    if int(audible.sum()) < _MIN_ACTIVE:
        return None
    # Subtract a centered 1.24 s local mean. Do not pad discontinuities at
    # clip boundaries, which could otherwise make unrelated files line up.
    times = np.arange(n)
    low, high = np.maximum(0, times - 15), np.minimum(n, times + 16)
    sums = np.zeros((n + 1, _BANDS), dtype=np.float64)
    np.cumsum(levels, axis=0, dtype=np.float64, out=sums[1:])
    changes = levels - ((sums[high] - sums[low]) / (high - low)[:, None]).astype(np.float32)
    changes -= 0.45 * changes.mean(axis=1, keepdims=True)
    changes[~audible] = 0
    changes[np.mean(changes ** 2, axis=1) < 0.4] = 0
    if np.count_nonzero(changes.any(axis=1)) < _MIN_ACTIVE:
        return None
    # The floor prevents boosting quiet, nearly unchanging bands into evidence.
    changes /= np.maximum(2.5, np.sqrt(np.mean(changes ** 2, axis=0)))
    quantized = np.rint(np.clip(40 * changes, -127, 127)).astype(np.int8)
    encoded = base64.b64encode(zlib.compress(quantized.tobytes(), 1)).decode("ascii")
    return dict(version=1, hz=_HZ, frames=n, data=encoded,
                duration=round(n / _HZ if duration is None else duration, 4))


def audio_signature(path: Path) -> dict | None:
    """Analyze up to the first hour of a local proxy. Never save decoded audio."""
    from . import engine

    src = engine._local(path)
    if not src.is_file():
        return None
    args = [*engine._base(), "-loglevel", "error", *engine._input(src),
            "-map", "0:a:0", "-vn", "-sn", "-dn", "-t", str(_MAX_SECONDS),
            "-af", f"aresample={_RATE}:async=1:first_pts=0", "-ac", "1", "-ar", str(_RATE),
            "-f", "s16le", "pipe:1"]
    blocks = []
    # Half-hop padding at each end centers the first estimate at 20 ms.
    tail = bytes(_HOP)
    samples = 0
    with subprocess.Popen(args, cwd=engine.ROOT, env=engine._child_env(),
                          creationflags=engine._FLAGS, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as proc:
        try:
            while True:
                chunk = proc.stdout.read(250 * _HOP * 2)
                samples += len(chunk) // 2
                raw = tail + (chunk or bytes(_HOP))
                if len(raw) >= 4 * _HOP:
                    features = _band_levels(raw)
                    blocks.append(features)
                    tail = raw[len(features) * _HOP * 2:]
                else:
                    tail = raw
                if not chunk:
                    break
        except BaseException:
            proc.kill()
            raise
    if proc.returncode or samples < _MIN_FRAMES * _HOP:
        return None
    return _signature_from_db(np.concatenate(blocks), samples / _RATE)


def _decode(sig):
    """Validate locally stored descriptors, including the uncompressed size."""
    if not isinstance(sig, dict) or sig.get("version") != 1 or sig.get("hz") != _HZ:
        return None
    n, data = sig.get("frames"), sig.get("data")
    if type(n) is not int or not _MIN_FRAMES <= n <= _MAX_FRAMES:
        return None
    size = n * _BANDS
    if not isinstance(data, str) or len(data) > 2 * size:
        return None
    decoder = zlib.decompressobj()
    try:
        buf = decoder.decompress(base64.b64decode(data, validate=True), size + 1)
    except (ValueError, zlib.error):
        return None
    if len(buf) != size or not decoder.eof or decoder.unused_data:
        return None
    return np.frombuffer(buf, dtype=np.int8).reshape(n, _BANDS).astype(np.float32) / 40


def _integral(values):
    return np.r_[0., np.cumsum(values, dtype=np.float64)]


def _correlations(a, b):
    """All linear lags, normalized by the energy of just their shared interval."""
    n, m = len(a), len(b)
    length = 1 << (n + m - 2).bit_length()
    spectrum = np.zeros(length // 2 + 1, dtype=np.complex128)
    # One band at a time bounds FFT memory even for two hour-long recordings.
    for x, y in zip(a.T, b.T):
        spectrum += np.fft.rfft(x[::-1], length) * np.fft.rfft(y, length)
    dot = np.fft.irfft(spectrum, length)[:n + m - 1]
    lag = np.arange(1 - n, m)  # b time minus a time
    lo, hi = np.maximum(0, -lag), np.minimum(n, m - lag)
    ea, eb = (np.einsum("ij,ij->i", t, t) for t in (a, b))
    aa, ab = ea > 0.15, eb > 0.15
    sa, sb, ca, cb = map(_integral, (ea, eb, aa, ab))
    denom = np.sqrt((sa[hi] - sa[lo]) * (sb[hi + lag] - sb[lo + lag]))
    active = np.minimum(ca[hi] - ca[lo], cb[hi + lag] - cb[lo + lag])
    corr = np.clip(dot / np.maximum(denom, 1e-6), -1, 1)
    return lag, hi - lo, active, corr, aa, ab


def _evidence(x, y, ax, ay, start):
    """Count non-overlapping windows corroborating one constant delay."""
    edges = np.linspace(0, len(x), len(x) // _WINDOW + 1, dtype=int)

    def sums(v):
        return np.diff(_integral(v)[edges])

    dot = sums(np.einsum("ij,ij->i", x, y))
    norm = np.sqrt(sums((x * x).sum(axis=1)) * sums((y * y).sum(axis=1)))
    active = sums(ax & ay)
    good = (active >= 14) & (dot >= 0.30 * norm)
    informative = sums(ax | ay) >= 14
    # Limit an audio-only clock to intervals with actual supporting sound.
    # Bridge one quiet window only when both neighbours agree. A shared intro
    # does not synchronize the silent remainder of two different recordings.
    covered = good.copy()
    covered[1:-1] |= good[:-2] & ~informative[1:-1] & good[2:]
    changes = np.diff(np.r_[0, covered.astype(np.int8), 0])
    spans = [[(start + int(edges[i])) / _HZ, (start + int(edges[j])) / _HZ]
             for i, j in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))]
    return int(good.sum()), int(informative.sum()), int(active[good].sum()), spans


def align_audio(main_signature, alt_signature) -> dict | None:
    """Estimate alt_time = main_time + offset. Use only reliable results to edit.

    Score is spectral similarity (0..100), not a probability. Silent, missing or
    insufficient input gives None. Ambiguous or weak estimates include a reason.
    """
    a, b = _decode(main_signature), _decode(alt_signature)
    if a is None or b is None:
        return None
    lag, overlap, active, corr, aa, ab = _correlations(a, b)
    valid = (overlap >= _MIN_FRAMES) & (active >= _MIN_ACTIVE)
    if not valid.any():
        return None
    # Modest preference for longer support prevents short edge coincidences
    # from outranking a genuine offset over most of the shorter camera take.
    rank = corr * (0.74 + 0.26 * np.sqrt(overlap / min(len(a), len(b))))
    best = int(np.argmax(np.where(valid, rank, -np.inf)))
    shift = int(lag[best])
    size = int(overlap[best])
    x, y = max(0, -shift), max(0, shift)
    support, windows, common, spans = _evidence(a[x:x + size], b[y:y + size],
                                               aa[x:x + size], ab[y:y + size], x)
    # Include shorter competing overlaps so periodic tracks are still rejected
    # when the preferred alignment only just passes the minimum duration.
    alternatives = ((np.abs(lag - shift) > 5) & (overlap >= min(size // 2, _MIN_FRAMES))
                    & (active >= _MIN_ACTIVE // 2))
    runner = float(np.max(corr[alternatives], initial=0))
    left, peak, right = map(float, corr[best - 1:best + 2])
    delta = 0.0
    if peak > max(left, right):
        delta = 0.5 * (left - right) / (left - 2 * peak + right)
    reason = ""
    if peak < 0.37:
        reason = "两机位声音相似度过低"
    elif max(left, right) > peak + 0.01:
        # A peak just outside the overlap limit can leave a strong shoulder
        # inside it. Do not report that neighboring lag as the true delay.
        reason = "共同声音过短，无法定位完整的同步峰值"
    elif runner >= min(0.87 * peak, peak - 0.065):
        reason = "有多个相近的同步位置，可能存在重复声音"
    elif support < 3 or common < _MIN_ACTIVE or support < 0.55 * windows:
        reason = "共同声音过短，或不同时间段的同步证据不一致"
    return dict(offset=round((shift + delta) / _HZ, 3) or 0.0, score=int(round(100 * max(0, peak))),
                reliable=not reason, overlap=round(size / _HZ, 3), evidence=support,
                windows=windows, supported_spans=spans, reason=reason or "多个独立时间段支持同一偏移")
