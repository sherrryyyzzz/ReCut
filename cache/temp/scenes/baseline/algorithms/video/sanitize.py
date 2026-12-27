"""Apply user-selected audio and text redactions on the rendered file's clock."""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import tempfile

import cv2

from algorithms.video import engine

_FPS = engine._FPS
_RATE = engine._SAMPLE_RATE
_FADE = round(.008 * _RATE)
_GUARD = round(.12 * _RATE)
_EXTRA = round(.20 * _FPS)


def _frame_count(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 1 or not math.isclose(cap.get(cv2.CAP_PROP_FPS), _FPS, abs_tol=.001):
            raise ValueError("请使用工作台导出的完整 30 帧/秒 MP4")
        return count
    finally:
        cap.release()


def _rect(box, width, height):
    x, y, w, h = map(float, box)
    if not (0 <= x < 1 and 0 <= y < 1 and w > 0 and h > 0
            and x + w <= 1.001 and y + h <= 1.001):
        raise ValueError("文字遮挡框无效")
    # Include the antialiased glyph edges and round outwards to chroma pairs.
    border = max(4, math.ceil(.16 * min(w * width, h * height)))
    x0 = max(0, math.floor(x * width - border) // 2 * 2)
    y0 = max(0, math.floor(y * height - border) // 2 * 2)
    x1 = min(width, math.ceil(((x + w) * width + border) / 2) * 2)
    y1 = min(height, math.ceil(((y + h) * height + border) / 2) * 2)
    return x0, y0, x1 - x0, y1 - y0


def _merge(intervals, gap=0):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1] + gap:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _plan(events, media, frames):
    voices, masks = [], defaultdict(list)
    duration = frames / _FPS
    for event in events:
        start, end = float(event["start"]), float(event["end"])
        if not (0 <= start < end and start < duration and math.isfinite(end)):
            raise ValueError("处理时段不在成片内")
        end = min(end, duration)
        if event["kind"] == "voice":
            if not media.audio:
                raise ValueError("成片没有可处理的音轨")
            voices.append((max(0, math.floor(start * _RATE) - _GUARD),
                           min(frames * (_RATE // _FPS), math.ceil(end * _RATE) + _GUARD)))
        elif event["kind"] == "text":
            rect = _rect(event["box"], media.width, media.height)
            masks[rect].append((max(0, math.floor(start * _FPS) - _EXTRA),
                                min(frames, math.ceil(end * _FPS) + _EXTRA)))
        else:
            raise ValueError("仅可处理选中的人声和文字提示")
    if not voices and not masks:
        raise ValueError("请先选择需要处理的提示")
    return _merge(voices, 2 * _FADE), masks


def _gain(spans, lo, hi):
    """Piecewise sample gain. A balanced tree bounds expression depth on long edits."""
    if hi - lo == 1:
        start, end = spans[lo]
        return f"clip(max({start}-n,n-{end})/{_FADE},0,1)"
    mid = (lo + hi) // 2
    split = (spans[mid - 1][1] + spans[mid][0]) // 2
    return f"if(lt(n,{split}),{_gain(spans,lo,mid)},{_gain(spans,mid,hi)})"


def _audio_filter(spans, frames):
    samples = frames * (_RATE // _FPS)
    gain = _gain(spans, 0, len(spans))
    # Both channels fade outside the guard. Trim any residual AAC frame padding
    # so later passes stay on the same sample clock as the rendered video.
    return (f"aresample={_RATE}:async=1:first_pts=0,aformat=channel_layouts=stereo,"
            f"atrim=end_sample={samples},aeval='val(ch)*{gain}':c=same")


def _video_filter(masks):
    return ",".join(
        f"drawbox=x={x}:y={y}:w={w}:h={h}:color=black:t=fill:enable='between(n,{a},{b-1})'"
        for (x, y, w, h), intervals in masks.items() for a, b in _merge(intervals)
    )


def sanitize(source: Path, target: Path, events: list[dict], progress) -> Path:
    """Redact a new ReCut MP4 without editing the input. Times are [start, end) seconds.

    Voice edits mute the whole mix in the marked ranges. Text edits use solid
    masks covering the supplied normalized xywh rectangles. Untouched streams
    pass through without re-encoding. Callers must scan the new MP4 again.
    """
    source, target = engine._local(source), engine._local(target)
    if source == target or target.exists() or target.suffix.lower() != ".mp4":
        raise ValueError("请使用新的 MP4 路径保存处理结果")
    progress(0, "核对待处理时段")
    media = engine._probe(source)
    frames = _frame_count(source)
    try:
        voices, masks = _plan(events, media, frames)
    except (KeyError, TypeError, OverflowError) as exc:
        raise ValueError("隐私提示缺少有效时段或区域") from exc

    with tempfile.TemporaryDirectory(dir=engine.TEMP) as scratch:
        work = Path(scratch)
        result = work / "protected.mp4"
        args = ["-xerror", *engine._input(source), *engine._NO_META, "-map", "0:V:0"]
        # Read filters from project-local files even for many tightly spaced
        # events. The Windows command line stays independent of event count.
        if masks:
            vf = work / "video.filter"
            vf.write_text(_video_filter(masks), encoding="ascii")
            args += ["-/filter:v", str(vf), "-fps_mode", "passthrough",
                     *engine._H264, "-crf", "17", "-bf", "0", "-video_track_timescale", "90000"]
        else:
            args += ["-c:v", "copy"]
        if media.audio:
            args += ["-map", "0:a"]
            if voices:
                af = work / "audio.filter"
                af.write_text(_audio_filter(voices, frames), encoding="ascii")
                args += ["-/filter:a", str(af), *engine._AAC]
            else:
                args += ["-c:a", "copy"]
        args += ["-abort_on", "empty_output", "-movflags", "+faststart", str(result)]
        message = "分段静音并遮挡文字" if voices and masks else "分段静音" if voices else "遮挡文字"
        engine._run(args, lambda p: progress(.95*p, message), frames / _FPS)
        final = engine._probe(result)
        if (_frame_count(result) != frames or final.audio != media.audio
                or (final.width, final.height) != (media.width, media.height)):
            raise ValueError("处理后画面或音轨与成片不符，已取消本次修改")
        target.parent.mkdir(parents=True, exist_ok=True)
        result.rename(target)
    progress(1, "处理完成，准备复检")
    return target
