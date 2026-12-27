"""Read the final MP4 independently of the import tracker and editing labels."""
from __future__ import annotations

import logging
import math
import cv2

from algorithms.video import engine

_LOG = logging.getLogger("recut")
FPS = engine._FPS


def frame_map(plan, clips, *, audit_doc=None):
    """Map the FFmpeg clock. Only source-level inspection splits borrowed tails."""
    from algorithms.optimization.dialogue import expand
    selected = [c for c in expand(plan) if c["use"]]
    if not clips or len(selected) != len(clips):
        raise ValueError("成片镜头与复检时间表不一致")
    elapsed, start, ranges = 0., 0, []
    for choice, clip in zip(selected, clips):
        span = clip["end"] - clip["start"]
        elapsed += clip.get("duration", span)
        end = max(start + 1, round(elapsed * FPS))
        ranges.append(dict(origin=choice["id"], shot=choice["use"], start=start,
                           end=end, length=span, action=choice["action"],
                           **({"piece_start":choice["piece"]["start"]} if choice.get("piece") else {})))
        start = end
    if audit_doc is None or not any(row.get("lead_in") for row in selected):
        return ranges

    # A keep→replace transition may show the preceding alternate's tail.
    # It belongs to the preceding main event even though the renderer reads
    # the two adjacent alternate intervals as one continuous file range.
    shots = {s["id"]: s for s in audit_doc["shots"]}
    result = []
    for row, span in zip(selected, ranges):
        lead = row.get("lead_in", 0.)
        if lead:
            if not result or not row.get("lead_shot") or row.get("piece"):
                raise ValueError("提前换镜缺少前一个同期镜头")
            left = result[-1]
            primary = shots[left["origin"]]
            alternate = shots[row["lead_shot"]]
            audio_start = primary["end"]-primary["start"]-lead
            video_start = alternate["end"]-alternate["start"]-lead
            split = span["start"] + round(lead*FPS)
            if (not span["start"] < split < span["end"] or lead >= span["length"]
                    or min(video_start, audio_start) < -1.e-6):
                raise ValueError("提前换镜时段超出素材范围")
            left["main_length"] = audio_start
            result.append(dict(origin=left["origin"], shot=row["lead_shot"], action=row["action"],
                               start=span["start"], end=split, length=lead,
                               piece_start=max(0., video_start), main_start=max(0., audio_start)))
            span = dict(span, start=split, length=span["length"]-lead)
        result.append(span)
    return result


def _merge(events, active, hits, entry, frame, blocked):
    """Merge adjacent sightings per person, never across an edit boundary."""
    per_person = {}
    for hit in hits:
        who = hit["pid"]
        if who not in blocked:
            continue
        value = float(hit["score"])
        box = [float(c) for c in hit["box"]]
        if (not math.isfinite(value) or len(box) != 4 or not all(math.isfinite(c) for c in box)
                or min(box) < 0 or min(box[2:]) <= 0 or box[0]+box[2] > 1.001 or box[1]+box[3] > 1.001):
            raise ValueError("复检结果坐标无效")
        # Prefer corroborated detections and faces when a frame has both.
        rank = (bool(hit["reliable"]), hit["kind"] == "face", value)
        if who not in per_person or rank > per_person[who][0]:
            per_person[who] = (rank, hit, box)
    for who, (rank, hit, box) in per_person.items():
        previous = active.get(who)
        if previous is None or frame - previous["last"] > round(.28 * FPS):
            previous = dict(id=len(events)+1, pid=who, start_frame=frame, count=0,
                            shot=entry["shot"], origin=entry["origin"], action=entry["action"])
            events.append(previous)
            active[who] = previous
        previous["last"] = frame
        previous["count"] += 1
        if rank > previous.get("_rank", ()):
            pos = (frame-entry["start"]+.5) / (entry["end"]-entry["start"])
            previous.update(_rank=rank, frame=frame, at=round((frame+.5)/FPS,6),
                            source_pos=round(entry.get("piece_start",0.)+pos*entry["length"],6), kind=hit["kind"],
                            score=round(rank[-1], 4), reliable=rank[0], reason=hit["reason"],
                            box=[round(c,6) for c in box])


def inspect_video(path, doc, folder, plan, clips, progress, model_factory=None):
    path = engine._local(path)
    spans = frame_map(plan, clips, audit_doc=doc)
    expected = spans[-1]["end"]
    blocked = set(doc["settings"]["blocked"])
    illustrated = doc["id"] in {"edge","demo","sync"}
    coverage = {p:[] for p in sorted(blocked)}
    warnings, events, active = [], [], {}
    models = None
    checked, count, current = 0, 0, 0
    initial_error = False
    progress(0, "加载成片复检参照")
    if blocked and not illustrated:
        try:
            if model_factory is None:
                from algorithms.detection.audit_models import AuditModels
                model_factory = AuditModels
            models = model_factory(doc,folder)
            coverage = {p:list(models.coverage.get(p,[])) for p in sorted(blocked)}
            warnings.extend(models.warnings)
            if any(kinds == ["face"] for kinds in coverage.values()):
                warnings.append("部分人物只有人脸参照，请另查背影和遮挡。")
            if any(kinds == ["body"] for kinds in coverage.values()):
                warnings.append("部分人物只有全身参照，请另查同款衣着和面部特写。")
            if not any(coverage.values()):
                models = None
        except Exception:
            _LOG.exception("Audit references unavailable")
            initial_error = True
            warnings.append("复检模型或参考图加载失败，需人工检查画面。")
            models = None

    masked = [c for c in plan if c["action"]=="mosaic"]
    if masked:
        warnings.append(f"已为 {len(masked)} 个镜头打码。请检查边缘、转头和遮挡。打码不会移除声音或衣着线索。")
        for field,label in (("mosaic_full","全画面打码"),("mosaic_review","位置需要复核")):
            shots = [str(i) for i,c in enumerate(plan,1) if c.get(field) and
                     (field=="mosaic_full" or not c.get("mosaic_full"))]
            if shots:
                warnings.append(f"主片第 {'、'.join(shots)} 段{label}。")

    cap = cv2.VideoCapture(str(path),cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-FPS) > .1:
            raise ValueError("成片无法解码或帧率异常，请重新合成")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            while current+1 < len(spans) and count >= spans[current]["end"]:
                current += 1
                active.clear()
            if models is not None:
                try:
                    _merge(events,active,models.scan(frame),spans[current],count,blocked)
                    checked += 1
                except Exception:
                    _LOG.exception("Frame audit failed at %s",count)
                    warnings.append(f"第 {count+1} 帧起人物复检中断，后续画面需人工检查。")
                    models = None
            count += 1
            if count % 8 == 0 or count == 1:
                text = "逐帧比对受限人物" if models else "解码成片核对帧数"
                progress(min(.99,count/expected), f"{text} · {count} / {expected} 帧")
    finally:
        cap.release()
    if not count or count != expected:
        raise ValueError(f"成片解码不完整，预计 {expected} 帧，实际 {count} 帧，请重新合成")
    for event in events:
        event.pop("_rank",None)
        event["start"] = round(event["start_frame"]/FPS,6)
        event["end"] = round((event["last"]+1)/FPS,6)
    missing = [pid for pid,refs in coverage.items() if not refs]
    status = ("no_targets" if not blocked else "illustration" if illustrated else
              "incomplete" if initial_error or (any(coverage.values()) and checked != count)
              else "findings" if events else "limited" if missing or warnings else "no_match")
    audio = engine._probe(path).audio
    progress(1, "成片复检完成")
    return dict(status=status, frames=count, checked=checked, fps=FPS, duration=round(count/FPS,6),
                audio=audio, events=events, coverage=coverage, missing=missing, warnings=list(dict.fromkeys(warnings)),
                requires_review=status in ("incomplete","limited","findings","illustration"))
