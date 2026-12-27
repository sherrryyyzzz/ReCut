"""Project-local voice matching. No PCM or speaker embedding is persisted."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess

import numpy as np

from algorithms.video import engine


_RATE = 16000
_FRAME = 320            # 20-ms WebRTC VAD frames
_WINDOW = 82 * _FRAME   # 1.64 seconds
_STEP = 16 * _FRAME     # .32 seconds
_PAD = 10 * _FRAME
_ROOT = engine.ROOT / "models" / "voice"
_SPEAKER = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"


def _filterbank():
    """Kaldi-style 80-channel log Mel features, with the Nyquist bin left out."""
    bins = 1127.0 * np.log1p(np.arange(256) * (_RATE / 512 / 700))
    knots = np.linspace(1127.0 * np.log1p(20/700), 1127.0 * np.log1p(8000/700), 82)
    triangles = 1.0 - abs(bins[:, None] - knots[None, 1:-1]) / (knots[1] - knots[0])
    return np.maximum(0, triangles).astype(np.float32)


_MEL = _filterbank()
_TAPER = np.power(np.hanning(400), .85).astype(np.float32)


def _features(samples):
    # Mean normalization applies per utterance, not to the concatenated file.
    frames = np.lib.stride_tricks.sliding_window_view(samples, 400)[::160]
    x = frames - frames.mean(axis=1, keepdims=True)
    x[:, 1:] -= .97 * x[:, :-1].copy()
    x[:, 0] *= .03
    spec = np.fft.rfft(x * _TAPER, n=512)[:, :256]
    power = (np.abs(spec) ** 2).astype(np.float32)
    feat = np.log(np.maximum(power @ _MEL, np.finfo(np.float32).eps))
    return np.ascontiguousarray((feat - feat.mean(axis=0))[None])


def _audio(path, start=None, duration=None):
    source = engine._local(path)
    seek = ["-ss", f"{start:.6f}"] if start is not None else []
    limit = ["-t", f"{duration:.6f}"] if duration is not None else []
    cmd = [*engine._base(), "-loglevel", "error", "-xerror", *engine._input(source, *seek),
           "-map", "0:a:0", "-vn", "-sn", "-dn", *limit,
           "-af", "aresample=16000:async=1:first_pts=0", "-ar", "16000", "-ac", "1",
           "-f", "f32le", "pipe:1"]
    return subprocess.Popen(cmd, cwd=engine.ROOT, env=engine._child_env(),
                            creationflags=engine._FLAGS, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL)


def _reference(path, start, end):
    if not (math.isfinite(start) and math.isfinite(end) and start >= 0 and 2-1e-6 <= end-start <= 20+1e-6):
        raise ValueError("参考片段需要在 2–20 秒之间")
    with _audio(path, start, end-start) as proc:
        try:
            raw, _ = proc.communicate(timeout=40)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise ValueError("参考声音解码超时") from None
    if proc.returncode:
        raise ValueError("参考片段无音轨或解码失败")
    pcm = np.frombuffer(raw, dtype="<f4")
    if len(pcm) / _RATE < end-start-.065 or not np.isfinite(pcm).all():
        raise ValueError("参考片段超出可用声音范围")
    return pcm


def _blocks(path, duration):
    """Decode the saved track on its own clock with bounded memory and overlap."""
    size = _RATE * 32
    offset = 0
    tail = np.empty(0, np.float32)
    with _audio(path) as proc:
        try:
            while True:
                raw = proc.stdout.read(4 * size)
                if not raw:
                    break
                pcm = np.frombuffer(raw, dtype="<f4")
                if not np.isfinite(pcm).all():
                    raise ValueError("成片音轨采样无效")
                block = np.concatenate((tail, pcm))
                yield offset - len(tail), block
                tail = block[-2*_WINDOW:].copy()
                offset += len(pcm)
        finally:
            if proc.poll() is None and not proc.stdout.closed:
                proc.stdout.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    if proc.returncode or offset == 0 or offset / _RATE < duration - .15:
        raise ValueError("成片音轨解码不完整，请人工试听")


class _Models:
    def __init__(self):
        import openvino as ov
        import webrtcvad

        self._vad_type = webrtcvad.Vad
        core = ov.Core()
        self._voice = core.compile_model(str(engine._local(_ROOT / _SPEAKER)), "CPU",
                                         {"INFERENCE_NUM_THREADS": 2, "NUM_STREAMS": "1",
                                          "INFERENCE_PRECISION_HINT": "f32"})

    def embed(self, samples):
        features = _features(samples)
        # CAM++ reduces time by 2 before a 100-frame pooling kernel. Repeat
        # features cyclically for short windows without changing the audio.
        if features.shape[1] < 202:
            features = np.tile(features, (1, math.ceil(202/features.shape[1]), 1))[:, :202]
        output = self._voice(features)[0].ravel()
        norm = np.linalg.norm(output)
        if not np.isfinite(norm) or norm < 1e-6:
            raise ValueError("声音特征无效")
        return output / norm

    def regions(self, samples):
        if len(samples) == 0 or np.max(np.abs(samples)) < 1e-4:
            return []
        detector = self._vad_type(2)
        padded = np.pad(samples, (0, (-len(samples)) % _FRAME))
        pcm = (np.clip(padded, -1., 1.) * 32767).astype("<i2")
        scores = [detector.is_speech(chunk.tobytes(), _RATE)
                  for chunk in pcm.reshape(-1, _FRAME)]
        return _regions(scores, len(samples))


def _regions(scores, length):
    """Join brief syllable pauses but keep longer gaps available for other speakers."""
    spans = []
    first = last = None
    for i, score in enumerate(scores):
        if score:
            if first is None:
                first = i
            last = i
        elif first is not None and i - last >= 11:
            spans.append((first * _FRAME, (last+1) * _FRAME))
            first = last = None
    if first is not None:
        spans.append((first * _FRAME, min(length, (last+1) * _FRAME)))
    return spans


def _enroll(samples, models):
    voiced = models.regions(samples)
    if sum(end-start for start, end in voiced) < 1.25 * _RATE:
        raise ValueError("参考里清晰的人声不足，请选 3–10 秒单人说话")
    # Preserve the original waveform between the first and last speaking turns.
    a, b = voiced[0][0], voiced[-1][1]
    return models.embed(samples[max(0, a-_PAD):b+_PAD])


def _windows(a, b):
    """Window centres and conservative intervals on the output audio clock."""
    start = max(a, b - _WINDOW)
    offsets = list(range(a, start, _STEP))
    if len(offsets) > 1 and start - offsets[-1] < _STEP // 2:
        offsets.pop()
    offsets.append(start)
    for x in offsets:
        y = min(x+_WINDOW, b)
        mid = (x+y)//2
        left = a if x == a else mid - _STEP
        right = b if y == b else mid + _STEP
        yield x, y, left - _PAD, right + _PAD


def _hits(samples, offset, models, gallery, warnings):
    for start, end in models.regions(samples):
        if end - start < _RATE * .48:
            warnings.add("个别发声过短，无法可靠比对，请核对短句和插话。")
            continue
        for a, b, left, right in _windows(start, end):
            embedding = models.embed(samples[a:b])
            scores = {pid: float(np.max(vectors @ embedding)) for pid, vectors in gallery.items()}
            for pid, score in scores.items():
                if score < .33:
                    continue
                rival = max((v for key, v in scores.items() if key != pid), default=-1.)
                confident = score >= .50 and score-rival >= .08 and b-a >= _RATE
                yield dict(pid=pid, start=max(0., (left+offset)/_RATE), end=(right+offset)/_RATE,
                           score=round(min(score, 1.), 4), reliable=confident)


def _combine(events, duration):
    combined = []
    for item in sorted(events, key=lambda e: (e["pid"], e["start"])):
        start = round(item["start"], 4)
        end = min(round(item["end"], 4), duration)
        if end <= start:
            continue
        # Bridge brief within-utterance pauses, not separate speaking turns.
        if combined and combined[-1]["pid"] == item["pid"] and start <= combined[-1]["end"]+.36:
            prev = combined[-1]
            prev["end"] = max(prev["end"], end)
            prev["score"] = max(prev["score"], item["score"])
            prev["reliable"] |= item["reliable"]
        else:
            combined.append(dict(item, start=start, end=end))
    for item in combined:
        item["reason"] = ("与参考声音相符，请核对同段其他人声" if item["reliable"]
                          else "声音接近或样本较短，请先试听核对")
    return sorted(combined, key=lambda e: (e["start"], e["pid"]))


def scan(video: Path, references: dict[str, list[tuple[Path, float, float]]], progress) -> dict:
    """Match the rendered mix to each restricted person's local reference speech."""
    progress(0, "准备声音复检")
    video = engine._local(video)
    coverage = {pid: False for pid in references}
    warnings = set()
    events = []

    def finish():
        progress(1, "声音复检完成")
        return dict(coverage=coverage, events=events, warnings=sorted(warnings))

    if not references:
        return finish()
    info = engine._probe(video)
    if not info.audio:
        return finish()
    if not all(references.values()):
        warnings.add("部分受限人物没有参考声音，请补充单人发言片段或改为静音。")
    if not any(references.values()):
        return finish()

    gallery = {}
    try:
        models = _Models()
    except (OSError, RuntimeError, ImportError, ValueError):
        warnings.add("无法加载本地声音模型，请检查 models/voice 或改为静音。")
        return finish()

    for index, (pid, clips) in enumerate(references.items()):
        progress(.15*index/len(references), "提取参考声音")
        vectors = []
        for path, start, end in clips:
            try:
                samples = _reference(path, start, end)
                vectors.append(_enroll(samples, models))
            except ValueError as error:
                warnings.add(str(error))
            except (OSError, RuntimeError, subprocess.SubprocessError):
                warnings.add("部分参考声音提取失败，请重选清晰的单人片段。")
        if vectors:
            coverage[pid] = True
            gallery[pid] = np.stack(vectors)
    if not gallery:
        return finish()

    # If decoding or inference fails, never report a clean result from a partial scan.
    windows = []
    try:
        progress(.15, "逐段比对成片中的声音")
        for offset, pcm in _blocks(video, info.duration):
            windows.extend(_hits(pcm, offset, models, gallery, warnings))
            elapsed = (offset+len(pcm))/_RATE
            progress(.15+.83*min(1., elapsed/max(info.duration, .001)), "逐段比对成片中的声音")
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError):
        warnings.add("成片声音比对中断，未检查的部分请人工试听或静音。")
    events = _combine(windows, info.duration)
    return finish()
