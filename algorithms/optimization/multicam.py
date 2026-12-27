"""Build deterministic, non-overlapping alternate windows without using file names.

An offset is always alternate time minus main time. Frame features and speech
spectra are import-time signals, never paths or user-entered event labels.
"""
from __future__ import annotations
from statistics import median

from algorithms.optimization.visual_sync import align_visual, match_window
from algorithms.video.audio_sync import align_audio


def _supported(result):
    return result is not None and result.get("reliable") is True


def combine(audio, video):
    """Agreement uses the finer audio clock. Conflicting clocks cannot auto-match."""
    sound, picture = _supported(audio), _supported(video)
    if sound and picture and abs(audio["offset"] - video["offset"]) > .20:
        return None, "声音与画面的偏移差超过 0.20 秒，请手动复核"
    if not (sound or picture):
        return None, "没有足够独特的共同声音或画面变化"
    chosen = audio if sound else video
    method = "both" if sound and picture else "audio" if sound else "visual"
    info = dict(method=method, offset=chosen["offset"], overlap=chosen["overlap"],
                score=chosen["score"], audio=audio["score"] if sound else None,
                visual=video["score"] if picture else None,
                evidence=audio["evidence"] if sound else None)
    return info, ""


def _window(shot, timing, length):
    """Accept a whole shot, allowing up to 80 ms of codec/grid rounding at ends."""
    a = shot["start"] + timing["offset"]
    b = shot["end"] + timing["offset"]
    if b-a < .25 or a < -.08 or b > length+.08:
        return None
    lo, hi = max(a, 0.), min(b, length)
    if (hi-lo)/(b-a) < .93:
        return None
    return dict(start=round(lo,6), end=round(hi,6), origin=shot["id"], sync=timing)


def _resolve_overlaps(proposed):
    # Different main videos may be duplicates. Do not auto-assign one interval
    # to two events, or choose arbitrarily based on the file selection order.
    ordered=sorted(proposed,key=lambda x:x["start"])
    conflict=set()
    for i, window in enumerate(ordered):
        for j in range(i+1,len(ordered)):
            other=ordered[j]
            if other["start"] >= window["end"]-1e-5:
                break
            conflict.update((i,j))
    return [w for i,w in enumerate(ordered) if i not in conflict]


def find_windows(main_shots, primary, secondary, length, alt_id):
    """Find globally synchronized shots, or a distinct local event for short B-roll."""
    matches, reports = [], []
    for vid, main in primary.items():
        group = [s for s in main_shots if s["video"] == vid and s["role"]=="main"]
        audio = align_audio(main.get("audio"), secondary.get("audio"))
        visual = align_visual(main.get("visual"), secondary.get("visual"))
        timing, reason = combine(audio, visual)
        row = dict(main=vid, alt=alt_id, method="none", offset=None,
                   audio_offset=audio["offset"] if _supported(audio) else None,
                   visual_offset=visual["offset"] if _supported(visual) else None)
        if timing:
            from algorithms.video.local_sync import verifier
            corroborate = verifier(main.get("audio_proxy"), secondary.get("audio_proxy"), audio)
            row.update(timing)
            for s in group:
                clock = timing
                if timing["method"]=="audio":
                    if not any(s["start"] >= lo-.08 and s["end"] <= hi+.08
                               for lo,hi in audio["supported_spans"]):
                        if not corroborate(s):
                            continue
                        clock = dict(timing, phase_confirmed=True)
                window = _window(s, clock, length)
                if window:
                    matches.append(window)
            reason = ("只关联有共同声音支持的时段，请核对同期原声"
                      if timing["method"]=="audio" else "已估算两路素材的时间差")
        elif not (_supported(audio) and _supported(visual)):
            # Restrict per-shot searches to short inputs. Searching very long
            # repetitive programmes invites coincidental matches.
            candidates=[]
            if length<=180 and len(group)<=48:
                for s in group:
                    if s["end"]-s["start"] < 2.25:continue
                    local=match_window(main.get("visual"),secondary.get("visual"),s["start"],s["end"])
                    if not _supported(local) or local["score"]<86 or local["margin"]<.12:continue
                    hint,_=combine(None,local)
                    hint["method"]="local"
                    window=_window(s,hint,length)
                    if window:candidates.append(window)
            if candidates:
                row["method"]="local"
                # Three independent, separated anchors voting for the same
                # offset allow interpolation across a brief change of view.
                # Never extrapolate into unverified intros, outros or edits.
                offsets=[c["sync"]["offset"] for c in candidates]
                if len(candidates)>=3 and max(offsets)-min(offsets)<=.125:
                    lag=median(offsets)
                    anchors={c["origin"]:c for c in candidates}
                    timing=dict(method="anchors",offset=lag,score=min(c["sync"]["score"] for c in candidates),
                                audio=None,visual=None,evidence=len(candidates))
                    previous=None
                    for i,s in enumerate(group):
                        if s["id"] not in anchors:continue
                        if previous is not None and i==previous+2:
                            mid=group[i-1]
                            if mid["end"]-mid["start"]<=8.05:
                                guess=_window(mid,timing,length)
                                if guess:candidates.append(guess)
                        previous=i
                    row.update(timing)
                matches.extend(candidates)
                reason=("多个独立片段的时间差一致" if row["method"]=="anchors"
                        else "仅局部画面吻合，请逐段核对")
        row["reason"]=reason
        reports.append(row)
    result=_resolve_overlaps(matches)
    owners={s["id"]:s["video"] for s in main_shots}
    for row in reports:
        row["matched"]=sum(owners[w["origin"]]==row["main"] for w in result)
        if row["method"]!="none" and not row["matched"]:
            row["reason"]="没有完整覆盖的镜头，或多段主片争用同一时段"
    return result,reports


def apply_pairs(shots):
    """Only called on initial import. Manual edits subsequently take precedence."""
    primary={s["id"]:s for s in shots if s["role"]=="main"}
    ordinals={sid:i for i,sid in enumerate(primary,1)}
    for s in shots:
        if s["role"]!="alt" or "paired" not in s:continue
        key=s["paired"]
        source=primary[key]
        if abs((s["end"]-s["start"])-(source["end"]-source["start"])) > .15:
            s.pop("paired")
            s.pop("sync",None)
            continue
        label=source["event"] or f"同步 {ordinals[key]:03d}"
        source["event"]=s["event"]=label
        source["auto_event"]=s["auto_event"]=label
