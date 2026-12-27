"""Transient outfit cues. Colour can veto a join, never establish an identity."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Outfit:
    # Rows contain the torso, trousers/skirt and footwear. A false mask means
    # the region was clipped or unstable. Missing detail is not disagreement.
    colours: np.ndarray
    valid: np.ndarray


def sample(frame, box):
    """Describe central areas of an isolated, reasonably complete body box."""
    x, y, w, h = box
    height, width = frame.shape[:2]
    if (h*height < 50 or w*width < 14 or y < .002
            or not 1.35 <= h*height / (w*width) <= 5.5):
        return None
    roi = frame[round(y*height):round((y+h)*height), round(x*width):round((x+w)*width)]
    if roi.size == 0:
        return None
    small = cv2.resize(roi, (24, 56), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    # Downweight lightness variations between cameras. Work on medians of
    # separate bands so a shared shirt cannot swamp the rest of the image.
    regions = (lab[11:24, 6:18], lab[32:44, 5:19], lab[49:55, 3:21])
    colours = np.asarray([np.median(r, axis=(0,1)) for r in regions], dtype=np.float32)
    colours[:, 0] *= .50
    lower_visible = (y + h < .997)
    return Outfit(colours, np.array([True, lower_visible, lower_visible and h*height >= 74]))


def aggregate(samples):
    """Use a zone only if multiple independent observations agree."""
    if len(samples) < 2:
        return None
    rows = np.stack([s.colours for s in samples])
    valid = np.stack([s.valid for s in samples])
    centres = np.zeros((3, 3), dtype=np.float32)
    reliable = np.zeros(3, dtype=bool)
    minimum = max(2, int(np.ceil(.6 * len(samples))))
    for i in range(3):
        values = rows[valid[:, i], i]
        if len(values) < minimum:
            continue
        centre = np.median(values, axis=0)
        centres[i] = centre
        reliable[i] = np.count_nonzero(np.linalg.norm(values-centre, axis=1) <= 19) >= minimum
    return Outfit(centres, reliable) if reliable[0] else None


@dataclass(frozen=True)
class Comparison:
    similar_top: bool = False
    conflict: bool = False
    detail: str = ""
    only_top: bool = False


def compare(first, second):
    if first is None or second is None:
        return Comparison()
    top, lower, shoes = np.linalg.norm(first.colours - second.colours, axis=1)
    similar = bool(top <= 21)
    if not similar:
        return Comparison()
    valid = first.valid & second.valid
    if not valid[1]:
        return Comparison(True, False, "上衣相似，下装被截断或不稳定", True)
    if valid[1] and lower >= 39:
        return Comparison(True, True, "上衣相似，下装颜色有明显差异")
    if valid[2] and shoes >= 52:
        return Comparison(True, True, "上衣相似，鞋部颜色有明显差异")
    if valid[1] and valid[2] and max(lower, shoes) < 22:
        return Comparison(True, False, "上衣、下装和鞋部颜色接近")
    return Comparison(True, False, "上衣相似，其他部位不足以区分")
