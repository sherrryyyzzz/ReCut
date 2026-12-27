"""对剪切前后的画面做低分辨率比较，不读取素材，也不预测人物或运动。

取前一镜头的末帧和后一镜头的首帧。8×6 RGB 网格上分别计算整体亮度差、
局部色差和明暗布局差，三者的平方和开根号作为距离。色差取每格 RGB
差值的极差的一半，明暗布局差取亮度差的标准差，因而整体提亮不计入
色差或布局差。各分项和总分都是相似度，100 表示在该表示下没有差异。

旧项目只能比较整段特征的余弦相似度。两种方法的量尺不同，跨方法不作
降分判断。平均分只包含可测切点。阈值是供人工回看排序的启发式参数，
不能检测越轴、运动方向、声音、语义或隐私，也不能断言硬切是错误的。
"""

from dataclasses import dataclass
from math import hypot, isfinite, sqrt


_W, _H = 8, 6
_LOW_SCORE = 60
_LARGE_DROP = 15


def _duration(shot):
    return float(shot["end"]) - float(shot["start"])


def _window(crop, time):
    if crop is None:
        return 0., 0., 1.
    size = float(crop["size"])
    if not 0 < size <= 1:
        raise ValueError("无效的裁切比例")
    points = sorted((float(t), float(x), float(y)) for t, x, y in crop["points"])
    if not points or not all(isfinite(v) for p in points for v in p):
        raise ValueError("裁切路径不完整")
    # 首尾控制点范围之外保持最近的取景框。
    t, x, y = points[0]
    for t2, x2, y2 in points[1:]:
        if time < t2 and t2 > t:
            f = max(0., (time - t) / (t2 - t))
            x, y = x + f * (x2 - x), y + f * (y2 - y)
            break
        t, x, y = t2, x2, y2
    return max(0., min(x, 1 - size)), max(0., min(y, 1 - size)), size


def _axis(n, start, size):
    # 网格单元视为等面积小块。裁后每个目标格沿一轴最多覆盖两个源格。
    for i in range(n):
        left = n * start + i * size
        first = min(n - 1, int(left))
        right_weight = min(1., max(0., (left + size - first - 1) / size))
        yield first, min(n - 1, first + 1), right_weight


def _frame(raw, window):
    if raw is None or len(raw) != _W * _H * 3:
        return None
    values = [float(c) for c in raw]
    if not all(0 <= c <= 255 for c in values):
        return None
    x, y, size = window
    if size == 1:
        return values
    out = []
    xs = list(_axis(_W, x, size))
    for y0, y1, fy in _axis(_H, y, size):
        for x0, x1, fx in xs:
            for c in range(3):
                lo = 3 * (y0 * _W + x0) + c
                hi = 3 * (y1 * _W + x0) + c
                step = 3 * (x1 - x0)
                a = values[lo] * (1 - fx) + values[lo + step] * fx
                b = values[hi] * (1 - fx) + values[hi + step] * fx
                out.append(a * (1 - fy) + b * fy)
    return out


def _rgb_scores(a, b):
    lum_sum = lum_sq = color_sq = 0.
    for i in range(0, len(a), 3):
        r, g, blue = a[i] - b[i], a[i + 1] - b[i + 1], a[i + 2] - b[i + 2]
        delta = .2126 * r + .7152 * g + .0722 * blue
        lum_sum += delta
        lum_sq += delta * delta
        color_sq += ((max(r, g, blue) - min(r, g, blue)) / 2) ** 2
    count = _W * _H
    light = abs(lum_sum / count)
    color = sqrt(color_sq / count)
    layout = sqrt(max(0., lum_sq / count - light * light))
    differences = (hypot(light, color, layout), light, color, layout)
    return tuple(round(100 * max(0., 1 - distance / 255)) for distance in differences)


def _cosine(a, b):
    a, b = tuple(map(float, a)), tuple(map(float, b))
    if len(a) != len(b) or not a or any(v < 0 for v in a + b):
        return None
    length = hypot(*a) * hypot(*b)
    if not length or not isfinite(length):
        return None
    score = sum(x * y for x, y in zip(a, b)) / length
    return round(100 * min(1., score))


@dataclass(frozen=True)
class _Measurement:
    score: int | None = None
    method: str = "none"
    brightness: int | None = None
    color: int | None = None
    structure: int | None = None


def _measure(left, right, left_crop, right_crop):
    try:
        end = _window(left_crop, _duration(left) if left_crop else 0.)
        start = _window(right_crop, 0.)
    except (KeyError, TypeError, ValueError, OverflowError):
        return _Measurement()
    try:
        a = _frame(left.get("tail"), end)
        b = _frame(right.get("head"), start)
    except (TypeError, ValueError, OverflowError):
        a = b = None
    if a and b:
        score, brightness, color, structure = _rgb_scores(a, b)
        return _Measurement(score, "rgb", brightness, color, structure)
    try:
        score = _cosine(left.get("feature", []), right.get("feature", []))
    except (TypeError, ValueError, OverflowError):
        score = None
    return _Measurement(score, "feature") if score is not None else _Measurement()


def transition_score(left, right, left_crop=None, right_crop=None) -> int | None:
    """前镜头尾帧→后镜头首帧的视觉相似度，用于给备用素材排序。"""
    return _measure(left, right, left_crop, right_crop).score


def _cut(before, after, left, right, left_crop, right_crop, time, references=None):
    measure = _measure(left, right, left_crop, right_crop)
    ref = references.get((before, after)) if references is not None else None
    baseline = ref["score"] if ref and ref["method"] == measure.method else None
    changed = references is not None and (
        not ref or before != left["id"] or after != right["id"]
        or left_crop is not None or right_crop is not None
    )
    score = measure.score
    message = ""
    if measure.method == "none":
        reason = "缺少可比的画面特征"
        message = "无法评分，请回看切点"
    else:
        if measure.method == "feature":
            reason = "仅比较整段画面特征"
            if left_crop or right_crop:
                message = "缺少首尾帧，裁切效果需复核"
        else:
            parts = [(measure.brightness, "亮度"), (measure.color, "色彩"),
                     (measure.structure, "明暗布局")]
            _, name = min(parts)
            reason = "首尾画面接近" if score >= 95 else f"{name}变化最明显"
        if not message and score < _LOW_SCORE:
            message = "画面差异较大，建议回看"
        if not message and baseline is not None and baseline - score >= _LARGE_DROP:
            message = f"较原切点下降 {baseline - score} 分，建议回看"
    if references is not None and ref is None:
        reason = "新拼接 · " + reason
    return {
        "before": before, "after": after, "source_before": left["id"], "source_after": right["id"],
        "time": round(time, 3), "method": measure.method, "score": score, "baseline": baseline,
        "changed": changed, "warning": message, "reason": reason,
        "brightness": measure.brightness, "color": measure.color, "structure": measure.structure,
    }


def _sequence(items, references=None):
    elapsed = 0.
    cuts = []
    previous = None
    for origin, shot, crop in items:
        if previous is not None:
            before, left, left_crop = previous
            cuts.append(_cut(before, origin, left, shot, left_crop, crop, elapsed, references))
        elapsed += _duration(shot)
        previous = origin, shot, crop
    scores = [c["score"] for c in cuts if c["score"] is not None]
    mean = round(sum(scores) / len(scores)) if scores else None
    return cuts, mean, len(scores), elapsed


def analyze_continuity(shots, plan) -> dict:
    """比较主片与当前计划。before/after 使用主片 id，time 使用本版时间轴秒数。

    跳过镜头后产生的新切点没有对应基线。warning 非空表示建议人工回看，
    不作为自动禁止导出的依据。时长按完整采用的镜头区间计算，保留毫秒。
    """
    index = {s["id"]: s for s in shots}
    original = [(s["id"], s, None) for s in shots if s["role"] == "main"]
    before_cuts, before_score, before_count, before_duration = _sequence(original)
    references = {(c["before"], c["after"]): c for c in before_cuts}
    edited, changes = [], []
    skips = 0
    for pos, row in enumerate(plan):
        sid, use = row["id"], row["use"]
        duration = _duration(index[sid])
        if use is None:
            skips += 1
            next_duration = 0.
        else:
            shot = index[use]
            if row.get("angles"):
                # Do not score an interior change with the parent take's
                # unrelated first/last frame. Fall back to its scene features.
                for part in row["angles"]:
                    camera = index[part["use"]]
                    trimmed = dict(camera, start=camera["start"]+part["start"],
                                   end=camera["start"]+part["end"])
                    if part["start"] > 0:
                        trimmed.pop("head", None)
                    if part["end"] < _duration(camera)-1.e-5:
                        trimmed.pop("tail", None)
                    edited.append((sid, trimmed, None))
            else:
                # Move the picture boundary on both sides of an early cut.
                # Old boundary thumbnails no longer represent this join.
                lead = row.get("lead_in",0.)
                tail = plan[pos+1].get("lead_in",0.) if pos+1<len(plan) else 0.
                if lead or tail:
                    shot = dict(shot, start=shot["start"]-lead, end=shot["end"]-tail)
                    shot.pop("head" if lead else "tail", None)
                edited.append((sid, shot, row.get("crop")))
            next_duration = _duration(index[use])
        diff = round(next_duration - duration, 3)
        if diff:
            changes.append({"id": sid, "use": use, "delta": diff,
                            "reason": "跳过原镜头" if use is None else "替换镜头时长不同"})
    cuts, score, count, duration = _sequence(edited, references)
    reasons = []
    if skips:
        reasons.append(f"跳过 {skips} 段")
    if len(changes) > skips:
        reasons.append(f"{len(changes) - skips} 段替换素材时长不同")
    return {
        "original": before_score, "edited": score, "cuts": cuts, "original_cuts": before_cuts,
        "measured": count, "original_measured": before_count,
        "warnings": sum(bool(c["warning"]) for c in cuts),
        "duration_before": round(before_duration, 3), "duration_after": round(duration, 3),
        "duration_delta": round(duration - before_duration, 3),
        "duration_reason": "，".join(reasons) or "镜头时长未改变", "duration_changes": changes,
    }
