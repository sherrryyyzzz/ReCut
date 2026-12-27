"""Local, project-scoped face grouping for a sequential video scan.

An ID names a proposed cluster, not a verified identity. Never compare one
project's faces against another project's. Only thumbnail JPEGs go to disk.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import cv2
import numpy as np


_ROOT = Path(__file__).resolve().parents[2]
_MODELS = _ROOT / "models" / "face"
_YUNET = "face_detection_yunet_2023mar.onnx"
_SFACE = "face_recognition_sface_2021dec_int8.onnx"


def _unit(x: np.ndarray) -> np.ndarray:
    return x / max(float(np.linalg.norm(x)), 1e-8)


@dataclass
class _Person:
    feature: np.ndarray
    quality: float = -1.0
    samples: int = 1
    largest: float = 0.

    def observe(self, vector: np.ndarray) -> None:
        # Average unit embeddings with bounded history to allow pose changes.
        self.feature = _unit(self.feature * min(self.samples, 12) + vector)
        self.samples += 1


def _assign(known: list[_Person], vectors: list[np.ndarray], threshold: float,
            overlaps: np.ndarray | None = None) -> dict[int, int]:
    """Match each observation to its clear first choice, at most once per ID."""
    if not known or not vectors:
        return {}
    similarities = np.stack(vectors) @ np.stack([p.feature for p in known]).T
    # Supported optical motion can break a close tie but cannot promote an
    # embedding below the recognition threshold or persist across a cut.
    scores = similarities if overlaps is None else similarities + .08 * overlaps
    scores = np.where(similarities >= threshold, scores, -np.inf)
    best = scores.argmax(axis=1)
    clear = np.isfinite(scores.max(axis=1))
    if len(known) > 1:
        runner_up = np.partition(scores, -2, axis=1)[:, -2]
        clear &= scores.max(axis=1) > runner_up + .035
    assignments = {}
    for j in np.unique(best[clear]):
        rows = np.flatnonzero(clear & (best == j))
        order = rows[np.argsort(-scores[rows, j])]
        if len(order) == 1 or scores[order[0], j] > scores[order[1], j] + .035:
            assignments[int(order[0])] = int(j)
    return assignments


def _overlaps(faces: np.ndarray, width: int, height: int, count: int,
              predicted: dict[str, list[float]]) -> np.ndarray:
    """Pairwise IoU of YuNet detections and this frame's optical predictions."""
    boxes = faces[:, :4] / np.array([width, height, width, height])
    area = boxes[:, 2] * boxes[:, 3]
    result = np.zeros((len(faces), count))
    for j in range(count):
        box = predicted.get(f"p{j + 1}")
        if box is None:
            continue
        xy, wh = np.asarray(box).reshape(2, 2)
        start = np.maximum(boxes[:, :2], xy)
        end = np.minimum(boxes[:, :2] + boxes[:, 2:], xy + wh)
        intersection = np.maximum(end - start, 0).prod(axis=1)
        result[:, j] = intersection / np.maximum(1e-8, area + wh.prod() - intersection)
    return result


def _pose_quality(face: np.ndarray) -> float:
    """Prefer visible eyes and a centered nose when choosing the review image."""
    if len(face) < 15:
        return 1.
    left, right, nose, mouth_l, mouth_r = face[4:14].reshape(5, 2)
    axis = right - left
    eyes = float(np.linalg.norm(axis))
    if eyes < 1:
        return .5
    offset = abs(float((nose - (left + right) * .5) @ axis)) / (eyes * eyes)
    vertical = float(np.linalg.norm(mouth_l + mouth_r - left - right)) * .5
    separation = min(1., eyes / (.40 * float(face[2])), vertical / (.37 * float(face[3])))
    return (.5 + .5 * separation) * (1. - min(.5, offset))


def _flow_support(known, faces, vectors, threshold, overlaps, matched, eligible):
    """Keep uncertain detections from fragmenting a still-supported optical track.

    Nothing in this result counts as recognition. No feature or face gallery
    update is allowed. A clearly visible new face, a conflict or a crossing
    takes the regular detection path immediately.
    """
    held = {}
    if overlaps is None or not eligible or not known:
        return held
    for i, face in enumerate(faces):
        if i in matched:
            continue
        small = min(face[2:4]) < 32.
        if not small and (face[-1] >= .875 or _pose_quality(face) > .85):
            continue
        j = int(overlaps[i].argmax())
        pid = f"p{j + 1}"
        if (pid not in eligible or j in matched.values() or overlaps[i, j] < .70 or
                np.count_nonzero(overlaps[i] > .15) != 1 or
                np.count_nonzero(overlaps[:, j] > .15) != 1):
            continue
        scores = np.stack([p.feature for p in known]) @ vectors[i]
        # Compare a changed pose to a *single* temporary face sample from
        # the same continuous flow path. This sample never enters the gallery.
        reference = eligible[pid]
        agrees = (reference is not None and overlaps[i, j] >= .80
                  and reference @ vectors[i] >= max(.55, threshold))
        if (scores.max() >= threshold or (scores[j] < (.28 if small else .10) and not agrees)
                or np.any(np.delete(scores, j) >= min(threshold, max(.32, scores[j]-.035)))):
            continue
        held[i] = pid
    return held


def _portrait(frame: np.ndarray, face: np.ndarray) -> tuple[np.ndarray, float]:
    x, y, w, h = map(float, face[:4])
    height, width = frame.shape[:2]
    side = max(1, min(round(max(w, h) * 1.5), width, height))
    left = max(0, min(round(x + (w - side) / 2), width - side))
    top = max(0, min(round(y + (h - side) / 2), height - side))
    crop = frame[top:top + side, left:left + side]
    thumb = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA if side > 160 else cv2.INTER_LINEAR)
    center = cv2.cvtColor(thumb[25:135, 25:135], cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(center, cv2.CV_32F).var())
    quality = float(face[-1]) * math.sqrt(min(w, h)) * (1 + min(1, sharpness / 100))
    return thumb, quality * _pose_quality(face)


class _CpuEncoder:
    """Use the local SFace graph on the same aligned RGB crops as OpenCV.

    Choose one backend for the entire gallery. A mid-scan fallback would
    compare features from different quantized inference implementations.
    """

    def __init__(self, aligner, model):
        self.alignCrop = aligner.alignCrop
        self._model = model

    def feature(self, aligned):
        rgb = np.ascontiguousarray(aligned[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        return self._model([rgb])[0].copy()


def _encoder(reference=None):
    file = _MODELS / _SFACE
    if reference is None:
        reference = cv2.FaceRecognizerSF.create(str(file), "")
    try:
        import openvino as ov
        model = ov.Core().compile_model(str(file), "CPU", {
            "NUM_STREAMS": "1", "INFERENCE_NUM_THREADS": 2,
            "INFERENCE_PRECISION_HINT": "f32"})
        encoder = _CpuEncoder(reference, model)
        sample = encoder.feature(np.full((112, 112, 3), 128, np.uint8))
        if sample.size == 128 and np.isfinite(sample).all() and np.linalg.norm(sample) > 0:
            return encoder
    except (ImportError, OSError, RuntimeError, ValueError, AttributeError, TypeError, IndexError):
        pass
    return reference


class FaceIndex:
    """One instance per project scan. Call add once per sampled frame in order."""

    def __init__(self, project_dir: Path, *, min_confidence: float = .8,
                 min_similarity: float = .43) -> None:
        if not 0 < min_confidence <= 1 or not 0 < min_similarity <= 1:
            raise ValueError("人脸阈值必须大于 0 且不超过 1。")
        for model in (_YUNET, _SFACE):
            if not (_MODELS / model).is_file():
                raise FileNotFoundError(f"缺少 {model}，请运行 models/face/fetch_models.py。")
        self._detector = cv2.FaceDetectorYN.create(
            str(_MODELS / _YUNET), "", (320, 320), min_confidence, .3, 1000
        )
        self._encoder = cv2.FaceRecognizerSF.create(str(_MODELS / _SFACE), "")
        self.single_source = False
        self._folder = (Path(project_dir) / "faces").resolve()
        if not self._folder.is_relative_to(_ROOT):
            raise ValueError("人物缩略图只可保存到项目目录。")
        self._folder.mkdir(parents=True, exist_ok=True)
        self._known: list[_Person] = []
        self._threshold = min_similarity
        self.last_boxes: dict[str, list[float]] = {}
        self.flow_only: dict[str, tuple[list[float], np.ndarray]] = {}

    def accelerate_continuous_take(self):
        if self.single_source and not self._known and not isinstance(self._encoder, _CpuEncoder):
            self._encoder = _encoder(self._encoder)

    @property
    def weak_ids(self) -> set[str]:
        """IDs seen only in small face crops. They still need privacy coverage."""
        return {f"p{n}" for n, p in enumerate(self._known, 1) if 0 < p.largest < 32.}

    def add(self, frame_bgr: np.ndarray, t: float, *,
            predicted: dict[str, list[float]] | None = None,
            eligible: dict[str, np.ndarray | None] | None = None) -> list[str]:
        """Return IDs and expose this sample's normalized [x, y, width, height] boxes."""
        self.last_boxes = {}
        self.flow_only = {}
        if (not isinstance(frame_bgr, np.ndarray) or frame_bgr.dtype != np.uint8
                or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3
                or frame_bgr.size == 0):
            raise ValueError("需要非空的 8 位 BGR 视频帧。")
        h, w = frame_bgr.shape[:2]
        if min(w, h) < 16 or max(w, h) < 32:
            return []
        # A large face may exceed YuNet's usual size range. Retry a smaller
        # frame only when no detections were made at the original scale.
        sizes = [min(max(w, h), 640)]
        if sizes[0] > 448:
            sizes.append(320)
        for length in sizes:
            scale = length / max(w, h)
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            if min(size) < 16:
                continue
            frame = (frame_bgr if size == (w, h) else
                     cv2.resize(frame_bgr, size, interpolation=cv2.INTER_AREA))
            self._detector.setInputSize(size)
            _, detected = self._detector.detect(frame)
            if detected is not None and len(detected):
                # Some backends can yield infinities or wildly out-of-frame
                # landmarks on tiny, padded inputs. Reject before alignment.
                valid = np.isfinite(detected).all(axis=1)
                valid &= (np.abs(detected[:, :14]) <= 2 * max(size)).all(axis=1)
                valid &= (detected[:, 2:4] > 0).all(axis=1)
                valid &= (detected[:, :2] < size).all(axis=1)
                valid &= (detected[:, :2] + detected[:, 2:4] > 0).all(axis=1)
                faces = detected[valid].copy()
                if not len(faces):
                    continue
                faces[:, :14:2] *= w / size[0]
                faces[:, 1:14:2] *= h / size[1]
                break
        else:
            return []

        # Compute every correspondence against the same pre-frame snapshot.
        vectors = []
        for face in faces:
            aligned = self._encoder.alignCrop(frame_bgr, face)
            embedding = self._encoder.feature(aligned).reshape(-1)
            vectors.append(_unit(embedding))
        priors = _overlaps(faces, w, h, len(self._known), predicted) if predicted else None
        matched = _assign(self._known, vectors, self._threshold, priors)
        held = _flow_support(self._known, faces, vectors, self._threshold, priors, matched, eligible)
        result: list[str] = []
        for i, (face, vector) in enumerate(zip(faces, vectors)):
            if i in held:
                self.flow_only[held[i]] = (face[:4] / (w, h, w, h)).tolist(), vector
                continue
            if i in matched:
                j = matched[i]
                self._known[j].observe(vector)
            else:
                j = len(self._known)
                self._known.append(_Person(vector))
            person = self._known[j]
            key = f"p{j + 1}"
            x, y, fw, fh = map(float, face[:4])
            x0, y0 = max(0., x / w), max(0., y / h)
            x1, y1 = min(1., (x + fw) / w), min(1., (y + fh) / h)
            person.largest = max(person.largest, min((x1-x0)*w, (y1-y0)*h))
            if x1 > x0 and y1 > y0:
                self.last_boxes[key] = [round(a, 6) for a in (x0, y0, x1 - x0, y1 - y0)]
            thumb, quality = _portrait(frame_bgr, face)
            if quality > person.quality * 1.03:
                ok, data = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 88])
                if not ok:
                    raise RuntimeError("无法编码人物缩略图。")
                path = self._folder / f"{key}.jpg"
                if path.is_symlink():
                    raise ValueError("不允许写入链接形式的缩略图。")
                path.write_bytes(data.tobytes())
                person.quality = quality
            result.append(key)
        return result

    def people(self) -> list[dict[str, str]]:
        return [{"id": f"p{n}", "name": f"人物 {n}", "thumb": f"faces/p{n}.jpg"}
                for n in range(1, len(self._known) + 1)]
