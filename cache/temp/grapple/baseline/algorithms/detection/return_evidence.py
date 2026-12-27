"""Local evidence for repeated foreground performers across camera changes."""
import math
from collections import defaultdict

import cv2
import numpy as np

from . import motion_heads
from .audit_models import _FaceModel, _thumbnail
from .mask_links import _local


def candidates(doc, shots):
    if (sum(s.get("cut") == "hard" for s in shots) < 2
            or sum(bool(s.get("distant_group")) for s in shots) < 3
            or any(s.get("motion_masks") for s in shots)):
        return []
    # Require a good portrait, a sustained foreground appearance and another
    # observation well separated in time. Keep the cost of galleries bounded.
    first, peak, seen = {}, defaultdict(float), defaultdict(int)
    eligible = set()
    for s in shots:
        for pid, times in s.get("observed", {}).items():
            if len(times) < 4:
                continue
            first.setdefault(pid, s["start"])
            seen[pid] += len(times)
            for _, _, _, _, height in s.get("tracks", {}).get(pid, ()):
                peak[pid] = max(peak[pid], height)
            if s["start"]-first[pid] >= 12 and peak[pid] >= .16 and seen[pid] >= 18:
                eligible.add(pid)
    return sorted((p for p in doc["people"] if p["id"] in eligible
                   and p.get("thumb") and not p.get("secondary")),
                  key=lambda p: -peak[p["id"]])[:3]


def _proposals(net, image):
    tensor = cv2.resize(image, (640, 640))[:, :, ::-1].transpose(2, 0, 1)[None]
    result = net([tensor.astype(np.float32)/255.])
    score, box = result[0].reshape(-1), result[1].reshape(-1, 4)
    keep = ((score > .21) & (box[:, 3] > .014) & (box[:, 2] > .006)
            & (box > 0).all(1) & (box <= 1).all(1))
    rows = np.column_stack([score[keep], box[keep]*[1280, 720, 1280, 720]])
    return rows[np.argsort(-rows[:, 4])].round(3).tolist()


def _colour(image, box):
    _, x, y, w, h = box

    def roi(y0, y1, half):
        return image[max(0, int(y+y0*h)):int(y+y1*h),
                     max(0, int(x-w*half)):int(x+w*half)]

    patch, shirt = roi(-.5, .49, .49), roi(.49, 1.14, .55)
    if not patch.size or not shirt.size:
        return [0.]*7
    top = cv2.resize(patch, (12, 12), interpolation=cv2.INTER_AREA).astype(float)
    crown = top[:6, 2:-2].mean(2)
    tint = top[:5, 2:-2, 2]-top[:5, 2:-2, 0]
    return [round(float(a), 2) for a in (
        crown.mean(), (crown > 72).mean(), tint.mean(), top[5:9, 3:-3].mean(),
        top[9:11, 3:-3].mean(), (np.min(shirt, axis=2) > 130).mean(), np.median(shirt))]


def _feature(model, image, box):
    _, x, y, w, h = box
    size = round(max(w, h)*1.55)
    a = max(0, min(1280-size, round(x-size/2)))
    b = max(0, min(720-size, round(y-size/2)))
    return model.reference(cv2.resize(image[b:b+size, a:a+size], (144, 144)))


def collect(video, people, folder):
    """One streaming pass. Embeddings stay in memory and never enter the project."""
    local = _local(folder, video.get("source"), r"raw/[A-Za-z0-9_-]+\.[A-Za-z0-9]+")
    if not local:
        return
    model = _FaceModel()
    model.detector.setScoreThreshold(.61)
    gallery = {}
    for person in people:
        photo = _thumbnail(folder, person["thumb"])
        ref = model.reference(photo) if photo is not None else None
        if ref is not None:
            gallery[person["id"]] = ref
    if not gallery:
        return
    net = motion_heads._network()
    rows = {pid: [] for pid in gallery}
    end = video["duration"]
    cuts, previous = [0.], None
    cap = cv2.VideoCapture(str(local[0]), cv2.CAP_FFMPEG)
    try:
        total = math.ceil(end*10-1e-5)
        for _ in range(1+math.ceil(120*end)):
            ok, frame = cap.read()
            if not ok:
                break
            time = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not math.isfinite(time) or time >= end:
                break
            tiny = cv2.resize(frame, (80, 45), interpolation=cv2.INTER_AREA)
            if previous is not None and cv2.absdiff(tiny, previous).mean() > .19*255:
                cuts.append(round(time, 6))
            previous = tiny
            tick = len(next(iter(rows.values())))/10
            if time < tick-1e-5:
                continue
            if time > tick+.055:
                return
            image = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
            batch = {pid: [] for pid in gallery}
            count = 0
            for box in _proposals(net, image):
                vector = None
                if count < 3 and box[0] >= .47 and box[4] >= 30:
                    vector = _feature(model, image, box)
                    count += 1
                data = box + _colour(image, box)
                for pid, ref in gallery.items():
                    score = round(float(ref @ vector), 4) if vector is not None else 0.
                    batch[pid].append(data+[score])
            for pid, data in batch.items():
                rows[pid].append(data)
        if len(next(iter(rows.values()))) == total and len(cuts) >= 3:
            return cuts+[end], rows
    finally:
        cap.release()
