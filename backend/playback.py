"""Revision-scoped proxy screening. Never a publication or a privacy clearance."""
from __future__ import annotations

from configs.local import PROJECTS
from algorithms.video.engine import export_video, _local
from backend import projects


def location(doc):
    folder=_local(PROJECTS/doc["id"]/"playback")
    if not folder.is_relative_to(PROJECTS/doc["id"]):
        raise ValueError("预览路径无效")
    # A saved revision may have older whole-frame and fixed-seat masks.
    suffix="-recovery" if doc["settings"].get("mosaic") else "-dialogue" if doc["settings"].get("blocked") else ""
    path=folder/f"{int(doc['rev'])}{suffix}.mp4"
    if path.is_symlink():
        raise ValueError("预览文件不能是链接")
    return path


def screen(doc,progress):
    pid=doc["id"]
    dest=location(doc)
    result={"url":f"/api/projects/{pid}/playback/{doc['rev']}", "rev":doc["rev"]}

    def valid():
        return projects.get(pid)["rev"]==doc["rev"]

    if not valid():
        return {"stale":True}
    if not dest.is_file():
        sound = "main" if doc.get("preview_audio")=="main" else "follow"
        clips=projects.clips_for(doc,sound)
        # Use already-generated proxies. This preserves per-shot mutes and crop paths.
        proxies={str(PROJECTS/pid/v["source"]):str(PROJECTS/pid/v["proxy"]) for v in doc["videos"]}
        for item in clips:
            item["source"]=proxies[item["source"]]
            if item.get("audio"):
                item["audio"]["source"]=proxies[item["audio"]["source"]]
        def update(f,msg):
            if f<1:progress(f,msg)
        export_video(clips,dest,update)
        if not valid():
            dest.unlink(missing_ok=True)
            return {"stale":True}
    # Discard only stale, generated proxy files. A browser may keep a handle briefly.
    for old in dest.parent.glob("*.mp4"):
        version=old.stem.removesuffix("-presence").removesuffix("-multicam").removesuffix("-recovery").removesuffix("-avoid2").removesuffix("-dialogue")
        if version.isdecimal() and int(version)<doc["rev"] and not old.is_symlink():
            try:old.unlink()
            except OSError:pass
    return result
