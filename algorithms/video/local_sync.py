"""Test a previously measured camera clock against local microphone phase.

This is a secondary test only for short interior holes in an otherwise
well-supported clock. No candidate offset comes from this step.
"""
from functools import lru_cache
import subprocess

import numpy as np

_RATE = 8000


def _decode(path):
    from . import engine

    args = [*engine._base(), "-loglevel", "error", *engine._input(engine._local(path)),
            "-map", "0:a:0", "-vn", "-sn", "-dn", "-t", "182", "-ac", "1",
            "-ar", str(_RATE), "-f", "f32le", "pipe:1"]
    result = subprocess.run(args, cwd=engine.ROOT, env=engine._child_env(),
                            creationflags=engine._FLAGS, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, timeout=25, check=True)
    return np.frombuffer(result.stdout, np.float32)


def _agrees(a, b, strength):
    """GCC-PHAT. A strong unrelated lag, a repeated peak or silence vetoes."""
    if len(a) != len(b) or len(a) < _RATE or min(a.std(), b.std()) < 1.e-5:
        return False
    window = np.hanning(len(a))
    spec = np.fft.rfft(a*window) * np.fft.rfft(b*window).conj()
    corr = np.fft.irfft(spec / np.maximum(np.abs(spec), 1.e-8), n=len(a))
    peak = int(corr.argmax())
    margin = _RATE//100
    return (min(peak, len(a)-peak) <= margin and corr[peak] > strength*corr.std()
            and corr[peak] > 1.08*corr[margin*2:-margin*2].max())


def _supports(a, b, start, end, offset):
    i, j = round(start*_RATE), round(end*_RATE)
    delay = round(offset*_RATE)
    if min(i, i+delay) < 0 or j > len(a) or j+delay > len(b):
        return False
    x, y = a[i:j], b[i+delay:j+delay]
    if not _agrees(x, y, 12.):
        return False
    # Require two separated observations. One brief sound straddling a
    # second boundary would otherwise be counted in both of its neighbours.
    first = None
    for k in range(0, len(x)-_RATE+1, _RATE//2):
        if first is not None and k-first < 3*_RATE//2:
            continue
        if _agrees(x[k:k+_RATE], y[k:k+_RATE], 6.):
            if first is not None:
                return True
            first = k
    return False


def verifier(primary, secondary, audio):
    @lru_cache(maxsize=1)
    def samples():
        try:
            return _decode(primary), _decode(secondary)
        except (ValueError, OSError, subprocess.SubprocessError):
            return None

    def verify(shot):
        start, end = shot["start"], shot["end"]
        if (not primary or not secondary or audio.get("score", 0) < 60
                or audio.get("evidence", 0) < 8 or audio.get("overlap", 0) > 180
                or not 3 <= end-start <= 8.1):
            return False
        spans = audio["supported_spans"]
        if (not any(lo <= start and hi >= start-5 for lo, hi in spans)
                or not any(hi >= end and lo <= end+5 for lo, hi in spans)
                or not any(min(hi,end)-max(lo,start) >= 1. for lo,hi in spans)):
            return False
        pair = samples()
        return bool(pair and _supports(*pair, start, end, audio["offset"]))

    return verify
