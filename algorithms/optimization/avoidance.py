"""Additional positive-only warnings for edits without masks.

A suspect foreground colour can veto a view. It cannot assign an identity,
lift a guard, justify a crop, or override an explicit presence correction.
"""
from functools import lru_cache

import cv2
import numpy as np

from algorithms.detection import mask_links
from . import mosaic


@lru_cache(maxsize=160)
def _image(file):
    try:
        image = cv2.imdecode(np.fromfile(str(file[0]), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return
        pixels = cv2.resize(image, (120, 90)).astype(np.float32)
        light = pixels.mean(axis=2, keepdims=True)
        return (pixels-light)/(light+32)
    except (OSError, cv2.error):
        return None


def _profile(shot, pid, image):
    points = shot.get("tracks", {}).get(pid, ())
    if image is None or len(points) < 5 or pid not in shot.get("face_people", ()):
        return
    x, y, w, h = np.median([row[1:] for row in points], axis=0)
    if not .095 <= h < .5:
        return
    a, b = max(0, round(120*(x-.3*w))), round(120*(x+1.3*w))
    c, d = round(90*(y+1.16*h)), round(90*(y+1.75*h))
    cloth = image[c:d, a:b]
    if cloth.size >= 60:
        return np.median(cloth.reshape(-1, 3), axis=0)


def _reference(profiles):
    if len(profiles) < 2:
        return
    ref = np.median(profiles, axis=0)
    if (np.linalg.norm(ref) >= .16
            and np.mean(np.linalg.norm(profiles-ref, axis=1) < .07) >= .6):
        return ref


def _foreground(image, ref):
    if image is None or ref is None:
        return False
    pixels = (np.linalg.norm(image-ref, axis=2) < .105).astype(np.uint8)
    mask = cv2.morphologyEx(pixels, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    stats = cv2.connectedComponentsWithStats(mask, 8)[2][1:]
    return any(y+h >= 88 and y >= 36 and (x < 3 or x+w > 117)
               and w >= 24 and h >= 11 and area >= 300 for x, y, w, h, area in stats)


def prepare(doc, shots, folder):
    state = doc["settings"]
    selected = state["blocked"]
    raw = {s["id"]:s for s in doc["shots"]}
    views = mosaic._Views(raw, shots, folder)
    mosaic._camera_links(doc, shots, views, selected)
    manual = {s["id"] for s in shots if "people" in state.get("edits", {}).get(s["id"], {})
              or any(b.get("manual") or b["id"] in state.get("dismissed", {})
                     for b in s.get("bodies", ()))}

    def thumb(s):
        file = mask_links._local(views.folder, s.get("thumb"), r"thumbs/[A-Za-z0-9_-]+\.jpg")
        return _image(file) if file else None

    for pid in selected:
        ref = None
        if len(doc.get("videos", ())) > 1:
            profiles = [_profile(s, pid, thumb(s)) for s in raw.values()
                        if s["id"] not in manual and pid in s.get("face_people", ())]
            ref = _reference([p for p in profiles if p is not None])
        for shot in shots:
            sid = shot["id"]
            edit = state.get("edits", {}).get(sid, {})
            if (sid in manual or pid in edit.get("cleared", ()) or shot.get("exclude")
                    or shot.get("guard") or shot.get("hold") or pid in shot["people"]):
                continue
            rows = raw[sid].get("return_masks", {}).get(pid, ())
            if any(row.get("path") and not row.get("away") for row in rows):
                reason = "presence"
            elif (ref is not None and raw[sid].get("view", {}).get("simultaneous", 0) >= 2
                  and _foreground(thumb(raw[sid]), ref)):
                reason = "foreground"
            else:
                continue
            shot.update(guard=True, guard_ids=[pid], guard_reason=reason)
