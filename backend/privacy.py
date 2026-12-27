"""Stage a completed MP4, inspect those exact bytes, and keep the latest report."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
from uuid import uuid4

from configs.local import PROJECTS, OUT
from backend import projects
from algorithms.video.privacy import inspect_video
from algorithms.video.clues import augment
from algorithms.video.engine import export_video


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def _latest(doc):
    return PROJECTS/doc["id"]/"privacy"/"latest.json"


def _path(doc,record):
    pid = doc["id"]
    if record.get("filename"):
        name = record["filename"]
        if not re.fullmatch(r"Recut-"+re.escape(pid)+r"-[0-9a-f]{8}\.mp4",name):
            raise ValueError("成片文件名无效")
        path = OUT/name
    else:
        token = record["draft"]
        mode = record["mode"]
        if not re.fullmatch("[0-9a-f]{24}",token) or mode not in {"mute","main","follow"}:
            raise ValueError("试映文件无效")
        tag = "-fit" if record["align"] else ""
        path = PROJECTS/pid/"draft"/f"{doc['rev']}-{mode}{tag}-{token}.mp4"
    if path.is_symlink() or not path.resolve().is_relative_to(path.parent.resolve()):
        raise ValueError("无法使用链接形式的成片")
    return path


def _save(doc,record):
    file = _latest(doc)
    file.parent.mkdir(parents=True, exist_ok=True)
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(record,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    temp.replace(file)


def _load(doc):
    file = _latest(doc)
    if not file.is_file():
        return None
    record = json.loads(file.read_text(encoding="utf-8"))
    # Older drafts were never checked for speech or text. Do not silently promote them.
    if not record.get("report") or record.get("rev") != doc["rev"] or not _path(doc,record).is_file():
        return None
    return record


def _public(doc,record):
    report = {key:value for key,value in record.items() if key != "digest"}
    report["url"] = ("/api/output/"+record["filename"] if record.get("filename") else
                     f"/api/projects/{doc['id']}/draft/{_path(doc,record).name}")
    return report


def latest(doc):
    result = _load(doc)
    if not result:
        return None
    path = _path(doc,result)
    if _digest(path) != result["digest"]:
        raise ValueError("文件内容已改变，原复检记录已失效，请重新合成")
    return _public(doc,result)


def _validate(doc):
    if projects.get(doc["id"])["rev"] != doc["rev"]:
        raise ValueError("复检时工程发生更改，请重新导出")


def _publish(doc,record):
    source = _path(doc,record)
    target = OUT/f"Recut-{doc['id']}-{uuid4().hex[:8]}.mp4"
    temp = target.with_suffix(".part")
    # The preview may still be open in a Windows player. Never expose a
    # partial copy as an export, and never encode again after review.
    try:
        shutil.copyfile(source,temp)
        if _digest(temp) != record["digest"]:
            raise ValueError("试映文件已改变，请重新合成并复检")
        _validate(doc)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    record.pop("draft",None)
    record["filename"] = target.name
    _save(doc,record)
    try:source.unlink()
    except OSError:pass


def _prune(folder,keep):
    for path in folder.glob("*.mp4"):
        if path != keep and re.fullmatch(r"\d+-(main|follow|mute)(-fit)?-[0-9a-f]{24}\.mp4",path.name):
            try:path.unlink()
            except OSError:pass


def _scan(doc, record, plan, clips, progress):
    path = _path(doc,record)
    before = _digest(path)
    folder = PROJECTS/doc["id"]
    audit = inspect_video(path,doc,folder,plan,clips,lambda f,m:progress(.6*f,m))
    augment(audit,path,doc,folder,plan,clips,record["mode"],lambda f,m:progress(.6+.4*f,m))
    if record.get("changes"):
        audit["requires_review"] = True
    if _digest(path) != before:
        raise ValueError("复检期间文件已改变，请重新合成")
    _validate(doc)
    record.update(digest=before, report=uuid4().hex[:24], audit=audit, approved=False, reviewed=[])


def render(doc, mode, align, preview, draft, approve, reviewed, progress):
    clips = projects.clips_for(doc,mode,align)
    _, plan = projects.decisions(doc)
    _validate(doc)
    if draft:
        record = _load(doc)
        if (not record or record.get("draft") != draft or record["mode"] != mode
                or record["align"] != align or preview):
            raise ValueError("试映版或参数已更新，请重新合成")
        expected = {e["id"] for e in record["audit"]["events"]}
        if record["audit"]["requires_review"] and (not approve or set(reviewed)!=expected):
            raise ValueError("请逐项复核提示并确认已检查画面")
        record.update(approved=bool(approve),reviewed=sorted(expected))
    else:
        record = dict(rev=doc["rev"],draft=uuid4().hex[:24],mode=mode,align=align)
        target = _path(doc,record)
        try:
            export_video(clips,target,lambda p,m:progress(.48*p,m if p<1 else "已合成，准备复检"),mode=="mute")
            _scan(doc,record,plan,clips,lambda p,m:progress(.48+.51*p,m))
        except Exception:
            target.unlink(missing_ok=True)
            raise
        _save(doc,record)
        _prune(target.parent,target)
        if preview or record["audit"]["requires_review"]:
            return _public(doc,record)
    progress(.995,"保存已复检的成片")
    _publish(doc,record)
    return _public(doc,record)


def _apply_ranges(items, intervals, duration):
    """Only allow adjustments to the associated, overlapping voice finding."""
    available = {e["id"]:e for e in items if e["kind"]=="voice"}
    for change in intervals:
        item = available.pop(change["id"],None)
        a,b = change["start"], change["end"]
        if (not item or not 0<=a<b<=duration or a>=item["end"] or b<=item["start"]):
            raise ValueError("请核对静音范围，须与对应声音提示重叠并在成片时长内")
        item.update(start=a,end=b,at=a)


def protect(doc, report, selected, progress, intervals=()):
    """Derive a new checked draft using verified findings and optional audio trims."""
    from algorithms.video.sanitize import sanitize
    _validate(doc)
    previous = _load(doc)
    if not previous or previous["report"] != report:
        raise ValueError("复检报告已更新，请重新查看")
    source = _path(doc,previous)
    if _digest(source) != previous["digest"]:
        raise ValueError("文件已变化，请重新合成")
    available = {e["id"]:e for e in previous["audit"]["events"] if e["kind"] in ("voice","text")}
    if not selected or len(set(selected))!=len(selected) or not set(selected)<=available.keys():
        raise ValueError("请选择本次报告中的声音或文字提示")
    items = [dict(available[key]) for key in selected]
    _apply_ranges(items,intervals,previous["audit"]["duration"])
    changes = dict(previous.get("changes", {}))
    for e in items:
        changes[e["kind"]] = changes.get(e["kind"],0)+1
    # Save only review positions to let the editor revisit a correction after rescanning.
    applied = list(previous.get("applied", []))
    applied.extend({key:e[key] for key in ("kind","start","end","at")} for e in items)
    record = dict(rev=doc["rev"],draft=uuid4().hex[:24],mode=previous["mode"],
                  align=previous["align"],changes=changes,applied=applied)
    target = _path(doc,record)
    clips = projects.clips_for(doc,record["mode"],record["align"])
    _,plan = projects.decisions(doc)
    try:
        sanitize(source,target,items,lambda f,m:progress(.32*f,m))
        if _digest(source) != previous["digest"]:
            raise ValueError("处理期间原文件已变化，请重新合成")
        _scan(doc,record,plan,clips,lambda f,m:progress(.32+.68*f,m))
        if record["audit"]["audio"] != previous["audit"]["audio"]:
            raise ValueError("处理后音轨异常，请重新合成")
        _save(doc,record)
    except Exception:
        target.unlink(missing_ok=True)
        raise
    _prune(target.parent,target)
    return _public(doc,record)


def rescan(doc,filename,progress):
    record = _load(doc)
    if not record or not filename or record.get("filename") != filename:
        raise ValueError("当前工程没有对应的最新成片，请重新导出")
    if _digest(_path(doc,record)) != record["digest"]:
        raise ValueError("成片与工程记录不符，请重新合成")
    clips = projects.clips_for(doc,record["mode"],record["align"])
    _,plan = projects.decisions(doc)
    _scan(doc,record,plan,clips,progress)
    _save(doc,record)
    return _public(doc,record)
