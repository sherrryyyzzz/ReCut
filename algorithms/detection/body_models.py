"""CPU inference for whole-person localization and project-local appearance matching."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


_ROOT = Path(__file__).resolve().parents[2]
_MODELS = _ROOT / "models" / "body"
_DETECTOR = "person-detection-retail-0013"
_ENCODER = "person-reidentification-retail-0288"
_WIDTH, _HEIGHT = 544, 320


def _validate(frame):
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size):
        raise ValueError("需要非空的 8 位 BGR 视频帧。")


def _tensor(image):
    # Both IR graphs already contain their own input transforms. Feed raw BGR.
    return np.ascontiguousarray(image.transpose(2, 0, 1)[None], dtype=np.float32)


def _letterbox(frame):
    h, w = frame.shape[:2]
    scale = min(_WIDTH / w, _HEIGHT / h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (_WIDTH - width) // 2, (_HEIGHT - height) // 2
    padded = np.full((_HEIGHT, _WIDTH, 3), 114, np.uint8)
    padded[top:top+height, left:left+width] = cv2.resize(frame, (width, height))
    return _tensor(padded), (left, top, width, height)


def _decode(output, area, threshold):
    """Undo the actual integer padding rather than stretching portrait footage."""
    left, top, width, height = area
    accepted = []
    rows = output.reshape(-1, 7)
    valid = ((rows[:, 0] == 0) & (rows[:, 1] == 1) & (rows[:, 2] >= threshold)
             & (rows[:, 2] <= 1.) & np.isfinite(rows).all(axis=1))
    for _, _, score, x0, y0, x1, y1 in rows[valid].tolist():
        x0, x1 = [(x * _WIDTH - left) / width for x in (x0, x1)]
        y0, y1 = [(y * _HEIGHT - top) / height for y in (y0, y1)]
        # Ignore predictions centred on the empty border.
        if not (0 < x0 + x1 < 2 and 0 < y0 + y1 < 2):
            continue
        x0, y0, x1, y1 = max(0., x0), max(0., y0), min(1., x1), min(1., y1)
        if (x1 - x0) * width < 3 or (y1 - y0) * height < 10:
            continue
        accepted.append(([x0, y0, x1 - x0, y1 - y0], score))
    # The detector's DetectionOutput already performs non-maximum suppression.
    return sorted(accepted, key=lambda item: -item[1])


class BodyModels:
    """One sequential video analysis session. No model cache or identity state."""

    def __init__(self, *, min_confidence: float = .5):
        if not 0 < min_confidence <= 1:
            raise ValueError("人体检测阈值必须大于 0 且不超过 1。")
        self._threshold = min_confidence
        for name in (_DETECTOR, _ENCODER):
            for suffix in (".xml", ".bin"):
                path = _MODELS / (name + suffix)
                if not path.is_file() or not path.resolve().is_relative_to(_ROOT):
                    raise FileNotFoundError(f"缺少 {path.name}，请运行 models/body/fetch_models.py。")

        import openvino as ov
        core = ov.Core()
        settings = {"INFERENCE_NUM_THREADS": 2, "NUM_STREAMS": "1",
                    "INFERENCE_PRECISION_HINT": "f32"}
        self._detector, self._encoder = (
            core.compile_model(str(_MODELS / (name + ".xml")), "CPU", settings)
            for name in (_DETECTOR, _ENCODER)
        )

    def detect(self, frame_bgr: np.ndarray) -> list[tuple[list[float], float]]:
        """Return (normalized [x, y, width, height], confidence) pairs."""
        _validate(frame_bgr)
        image, area = _letterbox(frame_bgr)
        return _decode(self._detector(image)[0], area, self._threshold)

    def embed(self, frame_bgr: np.ndarray, box) -> np.ndarray | None:
        """Return a fresh unit vector or abstain on invalid, tiny or flat crops."""
        _validate(frame_bgr)
        coords = np.asarray(box, dtype=np.float64)
        if coords.shape != (4,) or not np.isfinite(coords).all():
            return None
        x, y, w, h = coords.tolist()
        if min(w, h) <= 0 or x >= 1 or y >= 1 or x + w <= 0 or y + h <= 0:
            return None
        height, width = frame_bgr.shape[:2]
        left, top = round(max(x, 0) * width), round(max(y, 0) * height)
        right, bottom = round(min(1, x+w) * width), round(min(1, y+h) * height)
        if right - left < 12 or bottom - top < 32:
            return None
        crop = cv2.resize(frame_bgr[top:bottom, left:right], (128, 256))
        if cv2.meanStdDev(crop)[1].max() < 3.:
            return None
        vector = self._encoder(_tensor(crop))[0].reshape(-1)
        length = float(np.linalg.norm(vector))
        if not np.isfinite(length) or length < 1e-6:
            return None
        return vector / length
