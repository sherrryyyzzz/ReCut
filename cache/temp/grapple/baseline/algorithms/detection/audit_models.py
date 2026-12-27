"""Independent, read-only comparison of decoded final frames against a local gallery.

The gallery is rebuilt for each audit. Neither input detections nor edits to shot
labels decide where to search. Only a confirmed body reassignment changes the
owner of that reference. Nothing from the rendered file trains the gallery.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import re

import cv2
import numpy as np

from .body_models import BodyModels, _validate
from .faces import _MODELS, _YUNET, _SFACE, _ROOT
from .reid import _associate


def _thumbnail(folder: Path, relative):
    """Read only thumbnails in this project's real faces directory."""
    if not isinstance(relative, str) or not re.fullmatch(
            r"faces/[A-Za-z0-9_-]+\.(?:jpg|jpeg|png)", relative):
        return None
    path = folder / relative
    try:
        if (path.resolve() != path or not path.is_file()
                or not 0 < path.stat().st_size <= 512 * 1024):
            return None
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is not None and max(image.shape[:2]) <= 512:
            return image
    except (OSError, RuntimeError, cv2.error):
        pass
    return None


class _FaceModel:
    """YuNet/SFace with a fresh detector and no tracker, thumbnails or disk writes."""

    def __init__(self):
        for name in (_YUNET, _SFACE):
            path = _MODELS / name
            if not path.is_file() or not path.resolve().is_relative_to(_ROOT):
                raise FileNotFoundError(name)
        self.detector = cv2.FaceDetectorYN.create(
            str(_MODELS / _YUNET), "", (320, 320), .74, .30, 1000)
        self.encoder = cv2.FaceRecognizerSF.create(str(_MODELS / _SFACE), "")

    def detect(self, image):
        height, width = image.shape[:2]
        edge = max(height, width)
        # Use the final image's pixels, not the editor's proxy or saved boxes.
        # A second, reduced pass recovers some close-ups outside YuNet's range.
        for target in ([min(edge, 800), 352] if edge > 448 else [edge]):
            w, h = round(width * target / edge), round(height * target / edge)
            if min(w, h) < 16 or max(w, h) < 32:
                continue
            scaled = image if edge == target else cv2.resize(
                image, (w, h), interpolation=cv2.INTER_AREA)
            self.detector.setInputSize((w, h))
            _, detections = self.detector.detect(scaled)
            if detections is None:
                continue
            results = []
            for row in detections:
                if not np.isfinite(row).all() or np.abs(row[:14]).max() > 2 * target:
                    continue
                x, y, a, b = map(float, row[:4])
                left, top = max(x, 0) / w, max(y, 0) / h
                dx, dy = min(x+a, w) / w - left, min(y+b, h) / h - top
                if dx <= 0 or dy <= 0:
                    continue
                face = row.copy()
                face[:14:2] *= width / w
                face[1:14:2] *= height / h
                aligned = self.encoder.alignCrop(image, face)
                vec = self.encoder.feature(aligned).reshape(-1)
                norm = np.linalg.norm(vec)
                if np.isfinite(norm) and norm > 1e-6:
                    results.append(([left, top, dx, dy], vec / norm))
            if results:
                return results
        return []

    def reference(self, image):
        # An ambiguous thumbnail must not enroll the face of a bystander.
        central = [vec for (x,y,w,h),vec in self.detect(image)
                   if x <= .5 <= x+w and y <= .5 <= y+h and w*h >= .035]
        return central[0] if len(central) == 1 else None


class _Gallery:
    def __init__(self, entries):
        self.ids = list(entries)
        self.matrix = None
        if self.ids:
            self.matrix = np.stack([vec for pid in self.ids for vec in entries[pid]])
            self.starts = np.cumsum([0] + [len(entries[pid]) for pid in self.ids[:-1]])

    def scores(self, vector):
        if self.matrix is None or vector is None:
            return {}
        similarities = np.clip(self.matrix @ vector, -1., 1.)
        # Multiple camera views of one person must not compete as separate IDs.
        best = np.maximum.reduceat(similarities, self.starts)
        return dict(zip(self.ids, best.tolist()))


def _clear_face(scores):
    ordered = sorted(scores, key=scores.get, reverse=True)
    if ordered and scores[ordered[0]] >= .50 and (
            len(ordered) == 1 or scores[ordered[0]] - scores[ordered[1]] >= .07):
        return ordered[0]
    return None


def _hit(pid, kind, score, box, reliable, reason):
    return dict(pid=pid, kind=kind, score=round(float(score), 4),
                box=[round(float(v), 6) for v in box],
                reliable=bool(reliable), reason=reason)


def _mark_collisions(hits):
    """Two simultaneous detections cannot both verify a single project ID."""
    groups = defaultdict(list)
    for hit in hits:
        groups[hit["pid"], hit["kind"]].append(hit)
    for (_, kind), observations in groups.items():
        if len(observations) <= 1:
            continue
        observations.sort(key=lambda hit: -hit["score"])
        lead = observations[0]["score"] - observations[1]["score"]
        for i, hit in enumerate(observations):
            if i or lead < (.07 if kind == "face" else .11):
                hit["reliable"] = False
                hit["reason"] = "同帧多人接近这一参照，请分别核对"
    return hits


class AuditModels:
    """One instance per render. Public state contains coverage and warnings only."""

    def __init__(self, doc, folder):
        folder = Path(folder).absolute()
        if not folder.is_relative_to(_ROOT) or folder.resolve() != folder:
            raise ValueError("复检仅支持项目目录内的素材")
        state = doc["settings"]
        self.coverage = {pid: [] for pid in state["blocked"]}
        self.warnings = []
        self._faces = self._bodies = None
        self._uniform = set()
        if not self.coverage:
            return
        names = {p["id"]:p["name"] for p in doc["people"]}
        names.update(state.get("labels", {}))
        face_paths = {p["id"]:p["thumb"] for p in doc["people"]
                      if p.get("thumb") and not p["thumb"].startswith("faces/track_")
                      and p["id"].startswith("p")}
        body_paths = defaultdict(dict)
        bindings = state.get("bindings", {})
        for shot in doc["shots"]:
            for track in shot.get("bodies", []):
                pid = bindings.get(track["id"], track["person"])
                if track.get("uniform"):
                    self._uniform.update([pid, *track.get("possible", [])])
                # Zero usable observations can mean a fully overlapped or tiny
                # subject. Do not use a bystander's pixels as their identity.
                if track.get("thumb") and track.get("samples", 1) > 0:
                    body_paths[pid][track["thumb"]] = track.get("samples", 0)
        # Person-level thumbnails of b* IDs may be stale after reassignment.
        # Only the track-level records above are authoritative for bodies.
        faces, bodies = defaultdict(list), defaultdict(list)
        if self.coverage.keys() & (face_paths.keys() | body_paths.keys()):
            if face_paths:
                try:
                    self._faces = _FaceModel()
                    for pid, src in face_paths.items():
                        image = _thumbnail(folder, src)
                        vec = self._faces.reference(image) if image is not None else None
                        if vec is not None:
                            faces[pid].append(vec)
                except Exception:
                    self._faces = None
                    faces.clear()
                    self.warnings.append("人脸模型加载或参照提取失败，本次未覆盖人脸比对。")
            if self.coverage.keys() & body_paths.keys():
                try:
                    self._bodies = BodyModels(min_confidence=.42)
                    for pid, paths in body_paths.items():
                        for src in sorted(paths, key=paths.get, reverse=True):
                            image = _thumbnail(folder, src)
                            vec = self._bodies.embed(image, [0,0,1,1]) if image is not None else None
                            if vec is not None:
                                bodies[pid].append(vec)
                except Exception:
                    self._bodies = None
                    bodies.clear()
                    self.warnings.append("全身模型加载或参照提取失败，本次未覆盖全身比对。")
        self._face_refs, self._body_refs = _Gallery(faces), _Gallery(bodies)
        if not faces:
            self._faces = None
        if not self.coverage.keys() & bodies.keys():
            self._bodies = None
            if not self.coverage.keys() & faces.keys():
                self._faces = None
        for pid, kinds in self.coverage.items():
            if pid in faces:
                kinds.append("face")
            if pid in bodies:
                kinds.append("body")
            if not kinds:
                self.warnings.append(f"{names.get(pid,pid)} 缺少图像参照，请人工核对出镜画面。")

    def scan(self, frame_bgr):
        """Run on a single decoded frame. Inference errors must reach the caller."""
        _validate(frame_bgr)
        hits = []
        faces, recognized = {}, {}
        if self._faces is not None:
            for i,(box, vec) in enumerate(self._faces.detect(frame_bgr)):
                faces[i] = box
                scores = self._face_refs.scores(vec)
                recognized[i] = _clear_face(scores)
                best = max(scores.values(), default=0.)
                for pid in self.coverage:
                    score = scores.get(pid, -1.)
                    if score < .36 or (score < .50 and best-score > .07):
                        continue
                    reliable = recognized[i] == pid
                    reason = ("与受限人物的人脸参照吻合" if reliable else
                              "人脸相似，其他候选接近或证据较弱，请核对")
                    hits.append(_hit(pid, "face", score, box, reliable, reason))
        if self._bodies is None:
            return _mark_collisions(hits)
        # A collision must never promote a clothing-only match to a joint hit.
        counts = Counter(recognized.values())
        for i, pid in recognized.items():
            if counts[pid] > 1:
                recognized[i] = None
        people = self._bodies.detect(frame_bgr)
        heads = _associate(faces, {i:box for i,(box,_) in enumerate(people)})
        for i,(box, confidence) in enumerate(people):
            scores = self._body_refs.scores(self._bodies.embed(frame_bgr, box))
            face_pid = recognized.get(heads.get(i))
            for pid in self.coverage:
                score = scores.get(pid, -1.)
                rival = max((s for p,s in scores.items() if p != pid), default=-1.)
                if score < .52 or (score < .80 and rival-score > .11 and face_pid != pid):
                    continue
                if face_pid == pid:
                    reason, reliable = "同一位置的人脸与全身外观均吻合", True
                elif face_pid is not None:
                    reason, reliable = "全身外观相似，但人脸指向另一人，请核对", False
                elif counts[pid] > 1 or pid in self._uniform or score-rival < .11:
                    reason, reliable = "服装相似或多人外观接近，请核对", False
                elif score >= .86 and confidence >= .65:
                    reason, reliable = "全身外观高度相似，仍需核对人脸与服装", True
                else:
                    reason, reliable = "全身外观相似，缺少清晰人脸佐证", False
                hits.append(_hit(pid, "body", score, box, reliable, reason))
        return _mark_collisions(hits)
