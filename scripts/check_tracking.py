"""Optional, local-only Foreman QCIF tracking and time alignment regression.

Run from the project root with the original silent foreman_qcif.y4m file
in cache/temp. No network access, database updates or permanent outputs.
"""
from configs.local import CACHE
from pathlib import Path
import itertools
import subprocess
from tempfile import TemporaryDirectory

import cv2 as cv
import numpy as np

from algorithms.detection.faces import FaceIndex
from algorithms.detection.tracking import PersonTracker
from algorithms.video import engine
from backend import projects

SIZE = 176 * 144 * 3 // 2


def check_raw(data, folder, mask):
    tracker = PersonTracker(FaceIndex(folder))
    offset = data.index(b"\n") + 1
    ids, direct, flow = [], 0, 0
    for i in range(300):
        if data[offset:offset + 6] != b"FRAME\n":
            raise ValueError(f"第 {i+1} 帧格式不符，需原始 Y4M 文件")
        yuv = np.frombuffer(data, np.uint8, SIZE, offset + 6).reshape(216, 176)
        frame = cv.cvtColor(yuv, cv.COLOR_YUV2BGR_I420)
        if mask and 60 <= i < 78:
            frame.fill(0)
        boxes = tracker.step(frame, i * 1001 / 30000)
        ids.append(tuple(sorted(boxes)))
        direct += len(tracker.detected)
        flow += len(set(boxes) - tracker.detected)
        offset += SIZE + 6
    runs = [(key, sum(1 for _ in group)) for key, group in itertools.groupby(ids)]
    print("模拟遮挡" if mask else "原始帧", "检测", direct, "光流", flow, "连续区间", runs)
    if not ids[0] or ids[0] != ids[59] or ids[0] != ids[78] or not flow:
        raise RuntimeError("人物编号或连续追踪发生变化")
    if mask and any(ids[60:78]):
        raise RuntimeError("全黑时不应继续给出定位框")


def check_pair(data, folder):
    def run(*args, raw=None):
        subprocess.run([*engine._base(), "-loglevel", "error", *args],
                       input=raw, check=True, creationflags=engine._FLAGS, env=engine._child_env())

    a, b = folder / "a.mp4", folder / "b.mp4"
    run("-f", "yuv4mpegpipe", "-i", "pipe:0", "-an", *engine._H264, "-crf", "17", str(a), raw=data)
    run(*engine._input(a), "-an", "-vf",
        "crop=160:132:8:6,eq=contrast=1.08:brightness=0.06,tpad=start=30:start_mode=clone",
        *engine._H264, "-crf", "19", str(b))
    faces = FaceIndex(folder)
    doc = projects.make("temp", "test")
    sources = [("cam", "A", "main", a.name), ("cam2", "B", "alt", b.name)]
    projects.ingest(doc, sources, folder, faces, lambda *_: None)
    doc["people"] = faces.people()
    report = doc["sync_reports"][0]
    print("模拟双机位", report)
    print("各镜头", [(s["id"], s["start"], s["people"], s["tracking"]) for s in doc["shots"]])
    if report["matched"] != 2 or abs(report["offset"] - 1.001) > .07:
        raise RuntimeError("模拟双机位对齐结果偏离参考值")
    if len(doc["people"]) != 1:
        raise RuntimeError("本例应跨机位合并为一个人物")
    doc["settings"]["blocked"] = [doc["people"][0]["id"]]
    if projects.decisions(doc)[1][0]["action"] != "skip":
        raise RuntimeError("含受限人物的关联备用镜头不应入选")
    print("复核通过，受限人物同时出现在两个机位时，第一段已跳过。")


def main():
    cv.setNumThreads(2)
    path = CACHE / "temp" / "foreman_qcif.y4m"
    if not path.is_file() or path.stat().st_size != 11406644:
        raise SystemExit("请将完整的 Foreman QCIF 原始样片置于 " + str(path))
    data = path.read_bytes()
    for mask in (False, True):
        with TemporaryDirectory(dir=path.parent) as folder:
            check_raw(data, Path(folder), mask)
    with TemporaryDirectory(dir=path.parent) as folder:
        check_pair(data, Path(folder))


if __name__ == "__main__":
    main()
