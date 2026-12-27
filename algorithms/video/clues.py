"""Inspect text and speech in the final timebase. No transcripts or voiceprints on disk."""
from __future__ import annotations

from bisect import bisect_right
import logging
import math
import re
import unicodedata

from algorithms.video.engine import _local
from algorithms.video.privacy import frame_map, FPS

_LOG = logging.getLogger("recut")


def validate_clues(doc, persons):
    state = doc["settings"]
    profiles = state.get("clues", {})
    videos = {v["id"]: v for v in doc.get("videos", [])}
    if not profiles.keys() <= persons:
        raise ValueError("隐私线索对应的人物不存在")
    terms = list(state.get("keywords", []))
    for entry in profiles.values():
        terms.extend(entry.get("words", []))
        seen = set()
        for sample in entry.get("samples", []):
            vid, a, b = sample["video"], sample["start"], sample["end"]
            video = videos.get(vid)
            if not video or not video.get("audio"):
                raise ValueError("声音参照必须来自工程内有声素材")
            if not (0 <= a < b <= video["duration"]+.001 and 2-1e-6 <= b-a <= 20.000001):
                raise ValueError("声音参照须在原素材范围内，每段 2 至 20 秒")
            if (vid, a, b) in seen:
                raise ValueError("请移除重复的声音参照")
            seen.add((vid, a, b))
    def meaningful(word):
        return sum(c.isalnum() for c in unicodedata.normalize("NFKC",word))
    if any(meaningful(word)<2 or len(word)>64 for word in terms):
        raise ValueError("每个关键词最多 64 个字符，至少含两个文字或数字")


def inputs(doc, folder):
    state = doc["settings"]
    keywords, references = {}, {}
    if state.get("keywords"):
        keywords[""] = state["keywords"]
    sources = {v["id"]: v for v in doc.get("videos", [])}
    for pid in sorted(set(state["blocked"])):
        clues = state.get("clues", {}).get(pid, {})
        # Include only a manually supplied name, never generated labels like 人物 1.
        name = state.get("labels", {}).get(pid, "").strip()
        words = list(clues.get("words", []))
        if sum(c.isalnum() for c in name)>=2 and not re.fullmatch(r"(?:独立)?人物\s*\d+", name):
            words.append(name)
        if words:
            keywords[pid] = list(dict.fromkeys(words))
        references[pid] = [
            (_local(folder / sources[x["video"]]["source"]), x["start"], x["end"])
            for x in clues.get("samples", [])
        ]
    return keywords, references


def _voice(path, refs, progress):
    from algorithms.detection.speaker import scan
    return scan(path, refs, progress)


def _text(path, keywords, progress):
    from algorithms.detection.private_text import scan
    return scan(path, keywords, progress)


def _map_event(hit, kind, spans, ends, doc, mode):
    """Keep continuous ranges intact across edits. Map the cue to its actual source."""
    duration = ends[-1] / FPS
    a, b = float(hit["start"]), float(hit["end"])
    score = float(hit["score"])
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(score)
            and 0 <= a < b and a < duration and b <= duration+.1):
        raise ValueError("复检时间异常")
    b = min(duration, b)
    at = float(hit.get("at", a if kind == "voice" else (a+b)/2))
    if not math.isfinite(at):
        raise ValueError("定位时刻异常")
    frame = min(ends[-1]-1, int(max(a,min(at,b-1e-6))*FPS+1e-6))
    span = spans[bisect_right(ends,frame)]
    main = kind == "voice" and mode == "main"
    shot = span["origin"] if main else span["shot"]
    length = span["length"]
    offset = span.get("piece_start", 0.)
    if main:
        offset = span.get("main_start", offset)
        if "main_length" in span:
            length = span["main_length"]
        elif "piece_start" not in span:
            original = next(s for s in doc["shots"] if s["id"]==shot)
            length = original["end"]-original["start"]
    position = offset+(frame+.5-span["start"])/(span["end"]-span["start"])*length
    pid = hit["pid"]
    if pid not in doc["settings"]["blocked"] and (kind != "text" or pid != ""):
        raise ValueError("未登记的复检对象")
    event = dict(kind=kind,pid=pid,start=round(a,6),end=round(b,6),
                 origin=span["origin"],shot=shot,action=span["action"],
                 source_pos=round(position,6),frame=frame,at=round((frame+.5)/FPS,6),
                 origins=list(dict.fromkeys(s["origin"] for s in spans if s["end"]>a*FPS and s["start"]<b*FPS)),
                 score=round(score,4),reliable=bool(hit["reliable"]),reason=hit["reason"])
    if kind=="text":
        x,y,w,h = [float(v) for v in hit["box"]]
        if not (0<=x<x+w<=1.001 and 0<=y<y+h<=1.001):
            raise ValueError("文字定位异常")
        event["box"] = [x,y,min(w,1-x),min(h,1-y)]
    return event


def augment(audit, path, doc, folder, plan, clips, mode, progress):
    """Preserve independent scan outcomes. A failed detector cannot yield a clean pass."""
    keywords, refs = inputs(doc,folder)
    spans = frame_map(plan,clips,audit_doc=doc)
    ends = [s["end"] for s in spans]
    events, warnings = audit["events"], audit["warnings"]
    audit["visual_status"] = audit["status"]
    voice = dict(status="silent" if not audit["audio"] else "no_targets",coverage={})
    text = dict(status="incomplete",checked=0,terms=sum(map(len,keywords.values())))
    audit.update(voice=voice,text=text)
    failed = False
    if audit["audio"] and refs:
        valid = {pid:items for pid,items in refs.items() if items}
        voice.update(status="limited",coverage={pid:False for pid in refs})
        if valid:
            try:
                scan = _voice(path, valid, lambda f,m:progress(.3*f,m))
                mapped = [_map_event(e,"voice",spans,ends,doc,mode) for e in scan["events"]]
                events.extend(mapped)
                voice["coverage"].update({pid:bool(scan["coverage"].get(pid)) for pid in valid})
                warnings.extend(scan["warnings"])
                if all(voice["coverage"].values()) and not scan["warnings"]:
                    voice["status"] = "checked"
            except Exception:
                _LOG.exception("Speaker check unavailable")
                voice["status"] = "incomplete"
                failed = True
                warnings.append("声音比对中断，请人工核听或改为全部静音。")
        if not all(voice["coverage"].values()):
            warnings.append("部分受限人物缺少有效声音参照，请补充单人讲话片段或改为全部静音。")
    share = .3 if voice["coverage"] else 0
    try:
        result = _text(path,keywords,lambda f,m:progress(share+(1-share)*f,m))
        mapped = [_map_event(e,"text",spans,ends,doc,mode) for e in result["events"]]
        events.extend(mapped)
        if not 0 < result["checked"] <= audit["frames"]:
            raise ValueError("文字扫描帧数异常")
        warnings.extend(result["warnings"])
        text.update(status="limited" if result["warnings"] else "checked",
                    checked=int(result["checked"]),sample_fps=result.get("sample_fps"))
    except Exception:
        _LOG.exception("Text check unavailable")
        failed = True
        warnings.append("文字检测未完成，请检查本地模型并人工核对字幕与工牌。")
    events.sort(key=lambda e:e["start"])
    for i,e in enumerate(events,1):
        e["id"]=i
    audit["warnings"]=list(dict.fromkeys(warnings))
    if failed or audit["status"]=="incomplete":
        audit["status"]="incomplete"
    elif events:
        audit["status"]="findings"
    elif warnings:
        audit["status"]="limited"
    audit["requires_review"] |= bool(events or warnings or failed)
    progress(1,"完成画面、声音与文字复检")
