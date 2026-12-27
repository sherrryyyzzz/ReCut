"""Project-local body tracklets and conservative, reviewable cross-view identity links.

The gallery is built only after every camera has been analyzed. No appearance
descriptors, face vectors or reference frames are serialized in the project.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import uniform


# Initial operating points on cosine similarity, not calibrated probabilities.
AUTO = .73
REVIEW = .42
MARGIN = .09


def _associate(faces, bodies):
    """Use unambiguous head-in-body geometry. In crowds keep the evidence separate."""
    possible = defaultdict(list)
    for who, (x, y, w, h) in faces.items():
        for key, (u, v, a, b) in bodies.items():
            if (u + .08*a <= x+w/2 <= u + .92*a and v - .04*b <= y+h/2 <= v + .38*b
                    and w <= .82*a and h <= .55*b):
                possible[who].append(key)
    counts = Counter(k for hits in possible.values() for k in hits)
    return {hits[0]: pid for pid, hits in possible.items()
            if len(hits) == 1 and counts[hits[0]] == 1}


@dataclass(eq=False)
class Tracklet:
    key: str
    shot: dict
    rows: list = field(default_factory=list)
    observed: list = field(default_factory=list)
    spans: list = field(default_factory=list)
    faces: Counter = field(default_factory=Counter)
    samples: list = field(default_factory=list)
    best: float = 0.
    thumb: bytes | None = None
    instant: float = 0.
    person: str = ""
    anchor: str = ""
    prototype: np.ndarray | None = None
    link: dict = field(default_factory=dict)
    outfits: list = field(default_factory=list)
    outfit: uniform.Outfit | None = None
    lookalikes: set = field(default_factory=set)
    last_outfit: float = -1.

    def add(self, frame, t, box, direct, score, vector, face, outfit=None):
        if face:
            self.faces[face] += 1
        new = not self.spans or self.spans[-1][1] is not None
        if new:
            self.spans.append([t, None])
        if new or direct or t-self.rows[-1][0] >= .095:
            self.rows.append([t, *(round(float(c), 6) for c in box)])
        if not direct:
            return
        self.observed.append(t)
        if outfit is not None and len(self.outfits) < 16 and t-self.last_outfit >= .18:
            self.outfits.append(outfit)
            self.last_outfit = t
        if vector is not None and len(self.samples) < 16:
            vector = np.asarray(vector, dtype=np.float32).ravel()
            norm = np.linalg.norm(vector)
            if np.isfinite(norm) and norm > 1e-6:
                self.samples.append(vector / norm)
        h, w = frame.shape[:2]
        x, y, a, b = box
        quality = score * b * (1 if vector is not None else .75)
        if quality <= self.best * 1.08:
            return
        roi = frame[max(0,int(y*h)):min(h,round((y+b)*h)),
                    max(0,int(x*w)):min(w,round((x+a)*w))]
        if not roi.size:
            return
        ratio = min(1., 210 / max(roi.shape[:2]))
        if ratio < 1:
            roi = cv2.resize(roi, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", roi, [cv2.IMWRITE_JPEG_QUALITY, 87])
        if ok:
            self.best, self.thumb, self.instant = quality, jpg.tobytes(), t

    def prepare(self):
        self.outfit = uniform.aggregate(self.outfits)
        if len(self.faces) == 1:
            self.anchor = next(iter(self.faces))
        if self.samples:
            matrix = np.stack(self.samples)
            # Average around the most representative observation, rejecting
            # inconsistent views (often a pedestrian passing in front).
            affinities = matrix @ matrix.T
            keep = affinities[affinities.mean(axis=1).argmax()] >= .57
            self.samples = list(matrix[keep])
            center = matrix[keep].mean(axis=0)
            self.prototype = center / max(1e-6, np.linalg.norm(center))

    def record(self, folder):
        thumb = None
        if self.thumb:
            thumb = "faces/" + self.key + ".jpg"
            dest = folder / thumb
            if dest.is_symlink() or not dest.resolve().is_relative_to(folder):
                raise ValueError("人物预览路径无效")
            dest.write_bytes(self.thumb)
        for span in self.spans:
            if span[1] is None:
                span[1] = round(self.shot["end"]-self.shot["start"], 6)
        return dict(id=self.key, person=self.person, anchor=self.anchor, thumb=thumb,
                    time=self.instant, start=self.spans[0][0], end=self.spans[-1][1],
                    samples=len(self.samples), **self.link,
                    path=dict(points=self.rows, observed=self.observed, support=self.spans))


def _concurrent(a, b):
    if a.shot is not b.shot:
        return False
    return any(x < (v if v is not None else float("inf")) and u < (y if y is not None else float("inf"))
               for x,y in a.spans for u,v in b.spans)


def _compare(a, b):
    if a.prototype is None or b.prototype is None:
        return -1.
    return float(np.clip(a.prototype @ b.prototype, -1., 1.))


def _evidence(track, reference, score, method):
    return dict(method=method, reference=reference.key, candidate=reference.person,
                cross=track.shot["video"] != reference.shot["video"],
                similarity=round(score, 3) if score >= 0 else None)


def _joint_anchors(tracks):
    """Recover a common face ID in small, fragmented face observations.

    Require independent repeated face evidence in two cameras and agreement
    of their body descriptors. An isolated face hit cannot drive this vote.
    """
    votes = defaultdict(list)
    for tr in tracks:
        for pid, n in tr.faces.items():
            if n >= 2 and len(tr.samples) >= 2:
                votes[pid].append(tr)
    for tr in tracks:
        if len(tr.faces) < 2:
            continue
        choices = []
        for pid, n in tr.faces.items():
            if n < 2:
                continue
            score = max((_compare(tr, ref) for ref in votes[pid]
                         if ref.shot["video"] != tr.shot["video"]), default=-1.)
            if score >= .55:
                choices.append((score, pid))
        choices.sort(reverse=True)
        if choices and (len(choices) == 1 or choices[0][0]-choices[1][0] >= MARGIN):
            tr.anchor = choices[0][1]


def _find_lookalikes(tracks):
    """Discover conflicts before any greedy body association, in any camera order."""
    groups = defaultdict(list)
    for tr in tracks:
        groups[id(tr.shot)].append(tr)
    # Same-frame bodies must stay distinct. Near-identical ReID scores are
    # also a warning when clothing detail is missing (e.g. clipped feet).
    for group in groups.values():
        for i, a in enumerate(group):
            for b in group[:i]:
                if not _concurrent(a,b):
                    continue
                if uniform.compare(a.outfit,b.outfit).similar_top or _compare(a,b) >= AUTO:
                    a.lookalikes.add(b)
                    b.lookalikes.add(a)
    identified = [tr for tr in tracks if tr.anchor and tr.outfit is not None
                  and tr.faces[tr.anchor] >= 2]
    if not identified:
        return
    # Similar torsos with distinct face identities need not be co-visible.
    tops = np.array([tr.outfit.colours[0] for tr in identified])
    for i, a in enumerate(identified):
        for j in np.flatnonzero(np.linalg.norm(tops[:i]-tops[i], axis=1) <= 21):
            b = identified[j]
            if a.anchor != b.anchor and _compare(a,b) >= REVIEW:
                a.lookalikes.add(b)
                b.lookalikes.add(a)


def _review(tr, rows, reason, same_style):
    """Retain every plausible ID for symmetric restriction before user review."""
    choices = []
    seen = set()
    for score, ref in rows:
        if ref.person in seen:
            continue
        seen.add(ref.person)
        difference = uniform.compare(tr.outfit, ref.outfit)
        detail = difference.detail or ("可见区域有限" if tr.outfit is None or ref.outfit is None
                                       else "上衣颜色有差异")
        choices.append(dict(reference=ref.key, candidate=ref.person, similarity=round(score,3),
                            detail=detail))
    score, ref = rows[0]
    tr.link = _evidence(tr,ref,score,"review")
    tr.link.update(possible=[c["candidate"] for c in choices], choices=choices,
                   reason=reason, uniform=bool(same_style))


def _portrait(tr):
    """Match a truncated torso to repeated large facial detections in the same take.

    Cropped shoulders often last less than one detector interval. They need not
    compete against similarly dressed people elsewhere in the programme.
    """
    shot=tr.shot
    faces=shot.get("face_people",())
    if len(faces)!=1 or shot.get("view",{}).get("cuts") or not tr.rows:
        return False
    who=faces[0]
    if set(tr.faces)-{who}:
        return False
    times=set(shot.get("observed",{}).get(who,()))
    reliable=[p for p in shot.get("tracks",{}).get(who,())
              if p[0] in times and p[4] >= .175 and p[3]>=.105]
    if len(reliable)<3 or reliable[-1][0]-reliable[0][0]<.32:
        return False
    matches=0
    for t,x,y,w,h in tr.rows:
        if h < .56 or y+h<.92 or w<.20:
            continue
        near=min(reliable,key=lambda p:abs(p[0]-t))
        if abs(near[0]-t)>.22:
            continue
        _,u,v,a,b=near
        if not (x+.10*w<=u+a/2<=x+.90*w and y-.12*h<=v+b/2<=y+.61*h
                and a<=1.04*w and b<=.85*h):
            return False
        matches+=1
    if matches<max(1,.52*len(tr.rows)):
        return False
    tr.anchor=who
    return True


def link_tracks(tracks):
    """Anchor all cameras by face first, then compare independent full-body tracks."""
    gallery = defaultdict(list)
    count = 0
    for tr in tracks:
        tr.prepare()
    portraits={tr.key for tr in tracks if _portrait(tr)}
    _joint_anchors(tracks)
    _find_lookalikes(tracks)
    # A known face in the LAST camera can identify a back view in the first one.
    # Expose co-visible rivals as distinct references before resolving the
    # ambiguous single-person view, even if that view was imported first.
    ordered = sorted(tracks, key=lambda tr: (not bool(tr.anchor), not bool(tr.lookalikes),
                                             -min(4,len(tr.samples))))
    for tr in ordered:
        if tr.anchor and not any(_concurrent(tr, t) for t in gallery[tr.anchor]):
            tr.person = tr.anchor
            known = gallery[tr.person]
            if known:
                ref = max(known, key=lambda t:(tr.shot["video"] != t.shot["video"], _compare(tr,t)))
                score = _compare(tr, ref)
                method = "joint" if score >= .55 and min(tr.faces[tr.person],ref.faces[tr.person]) >= 2 else "face"
                difference = uniform.compare(tr.outfit, ref.outfit)
                risky = bool(tr.lookalikes or ref.lookalikes or difference.conflict)
                if (risky and (method != "joint" or difference.conflict) and score >= 0
                        and (tr.key not in portraits or difference.conflict)):
                    count += 1
                    tr.person = f"b{count}"
                    rows = [(score,ref)]
                    for pid, members in gallery.items():
                        if pid == ref.person or any(_concurrent(tr, t) for t in members):
                            continue
                        eligible = [t for t in members if t in ref.lookalikes or t in tr.lookalikes]
                        if eligible:
                            competitor = max(eligible, key=lambda t:_compare(tr,t))
                            value = _compare(tr, competitor)
                            if value >= REVIEW - MARGIN:
                                rows.append((value, competitor))
                    _review(tr, rows, "人脸或衣着证据不足，需确认轨迹归属", True)
                    gallery[tr.person].append(tr)
                    continue
                tr.link = _evidence(tr, ref, score, method)
            else:
                tr.link = dict(method="face")
                # A different face ID can be a profile or a lookalike in the
                # same uniform. Surface strong body evidence for human review.
                rivals = [(_compare(tr,t), t) for pid, group in gallery.items()
                          if pid not in tr.shot.get("face_people", [])
                          for t in group if t.shot["video"] != tr.shot["video"]
                          and not any(_concurrent(tr,s) for s in group)]
                rivals = [(score,r) for score,r in rivals if score >= .65 or
                           (score >= REVIEW and r in tr.lookalikes)]
                if rivals and tr.key not in portraits:
                    rivals.sort(key=lambda pair:-pair[0])
                    selected = [(score,r) for score,r in rivals if rivals[0][0]-score<MARGIN
                                or r in tr.lookalikes]
                    _review(tr, selected, "外观相似，但人脸编号不同", bool(tr.lookalikes))
            known.append(tr)
            continue
        ranking = []
        if tr.prototype is not None:
            for pid, members in gallery.items():
                if (pid in tr.shot.get("face_people", []) or
                        any(_concurrent(tr, t) for t in members)):
                    continue
                # Keep a fixed reference and face-anchored exemplars. Avoid
                # transitive chains where A resembles B, B resembles C, A != C.
                refs = [t for t in members if t.anchor or t.link["method"] != "body"]
                ref = max(refs, key=lambda t:_compare(tr,t))
                score = _compare(tr,ref)
                if score >= REVIEW - MARGIN:
                    ranking.append((score, ref))
        ranking.sort(key=lambda row: -row[0])
        tr.link = dict(method="new")
        if ranking and ranking[0][0] >= REVIEW:
            score, ref = ranking[0]
            separated = len(ranking) == 1 or score - ranking[1][0] >= MARGIN
            stable = min(len(tr.samples), len(ref.samples)) >= 2
            detail = uniform.compare(tr.outfit, ref.outfit)
            shared = [candidate for value,candidate in ranking
                      if value >= REVIEW and uniform.compare(tr.outfit,candidate.outfit).similar_top]
            same_style = bool(tr.lookalikes or ref.lookalikes or detail.conflict or
                              detail.only_top or len(shared) >= 2)
            # A single image can be compared manually but cannot silently
            # merge two different people. Never override contradictory faces.
            if (score >= AUTO and separated and stable and not tr.faces and len(ref.faces) <= 1
                    and not same_style and ref.link["method"] != "review"):
                tr.person = ref.person
                tr.link = _evidence(tr, ref, score, "body")
            else:
                selected = [(v,r) for v,r in ranking if
                            (v >= REVIEW and (score-v<MARGIN or r in shared))
                            or r in ref.lookalikes]
                # Within a near tie, present the locally consistent candidate
                # first. Keep the original cosines and all competing IDs.
                if detail.conflict and not separated:
                    for i, (value, other) in enumerate(selected[1:], 1):
                        other_detail = uniform.compare(tr.outfit,other.outfit)
                        if (score-value < MARGIN and other_detail.similar_top
                                and not other_detail.conflict and not other_detail.only_top):
                            selected.insert(0, selected.pop(i))
                            break
                reason = ("上衣相似，部分候选的下装或鞋部有明显差异" if detail.conflict else
                          "只能比对上衣，下装不可见或颜色不稳定" if detail.only_top else
                          "存在相似穿着的人物，缺少一致的人脸证据" if same_style else
                          "多位候选的外观相似度接近" if not separated else
                          "可用画面过少" if not stable else "外观不足以确认身份")
                _review(tr, selected, reason, same_style)
        if not tr.person:
            count += 1
            tr.person = f"b{count}"
        gallery[tr.person].append(tr)
    for tr in tracks:
        if tr.lookalikes and tr.link["method"] != "review":
            tr.link.update(uniform=True, reason="相似衣着已用人脸与全身证据核对"
                           if tr.link["method"] == "joint" else "存在相似穿着的人物，已保留独立轨迹")
        # Lookalikes point to each other; break cycles so private vectors can
        # be released as soon as the import finishes.
        tr.lookalikes.clear()


def _consolidate(doc, tracks):
    """Suppress redundant tiny-face fragments only under one supported body.

    Every direct observation must be assigned to that body and the fragment
    must never appear elsewhere or simultaneously with its anchor.
    """
    seen = Counter(pid for shot in doc["shots"] for pid in shot["face_people"])
    confirmed = {tr.person for tr in tracks if tr.link["method"] == "joint"}
    assigned = {tr.person for tr in tracks}
    hidden = set()
    for tr in tracks:
        if tr.person not in confirmed or tr.anchor != tr.person:
            continue
        s = tr.shot
        anchor_times = set(s["observed"].get(tr.person, []))
        for pid, votes in tr.faces.items():
            times = s["observed"].get(pid, [])
            points = s["tracks"].get(pid, [])
            if (pid in assigned or seen[pid] != 1 or not times or votes != len(times)
                    or not points or max(r[4] for r in points) > .12
                    or not anchor_times.isdisjoint(times)):
                continue
            hidden.add(pid)
            s["people"].remove(pid)
            s["face_people"].remove(pid)
            for key in ("tracks","support","observed","incomplete"):
                s[key].pop(pid, None)
    doc["people"] = [p for p in doc["people"] if p["id"] not in hidden]


class BodyIndex:
    """One import job, no global or cross-project identity state."""
    def __init__(self, folder, models):
        self.folder = Path(folder).resolve()
        (self.folder/"faces").mkdir(parents=True, exist_ok=True)
        self.models = models
        self.tracks = []
        self.live = {}
        self.tracker = None

    def observe(self, shot, frame, stamp, face_boxes, detected, reset):
        from .body_tracking import BodyTracker
        t = round(stamp-shot["start"], 6)
        if reset:
            for tr in self.live.values():
                if tr.shot is shot and tr.spans[-1][1] is None:
                    tr.spans[-1][1] = t
            self.live = {}
            self.tracker = BodyTracker(self.models)
        tracker = self.tracker
        boxes = tracker.step(frame, t)
        anchors = _associate({p:b for p,b in face_boxes.items() if p in detected}, boxes)
        stats = shot["tracking"]
        for name in ("body_direct", "body_flow"):
            stats.setdefault(name, 0)
        for key, tr in self.live.items():
            if key not in boxes and tr.spans[-1][1] is None:
                tr.spans[-1][1] = t
        for key, box in boxes.items():
            if key not in self.live:
                tr = Tracklet(f"track_{len(self.tracks)+1}", shot)
                self.live[key] = tr
                self.tracks.append(tr)
            direct = key in tracker.detected
            stats["body_direct" if direct else "body_flow"] += 1
            self.live[key].add(frame, t, box, direct, tracker.scores.get(key, 0.),
                               tracker.embeddings.get(key), anchors.get(key), tracker.outfits.get(key))

    def finish(self, doc):
        from .face_runs import collapse_fragments
        collapse_fragments(doc, self.tracks)
        for shot in doc["shots"]:
            shot["face_people"] = shot["people"][:]
        link_tracks(self.tracks)
        _consolidate(doc, self.tracks)
        people = {p["id"]:p for p in doc["people"]}
        best = {}
        next_number = len(people) + 1
        for tr in self.tracks:
            entry = tr.record(self.folder)
            tr.shot.setdefault("bodies", []).append(entry)
            if tr.person not in tr.shot["people"]:
                tr.shot["people"].append(tr.person)
            if tr.person not in people:
                people[tr.person] = dict(id=tr.person, name=f"人物 {next_number}", thumb=None)
                next_number += 1
            if tr.person.startswith("b") and tr.best > best.get(tr.person, -1):
                best[tr.person] = tr.best
                people[tr.person]["thumb"] = entry["thumb"]
        doc["people"] = list(people.values())
        for number, entry in enumerate(doc["people"], 1):
            entry["name"] = f"人物 {number}"
        doc["body_analysis"] = True
        self.live.clear()
        self.tracks.clear()
