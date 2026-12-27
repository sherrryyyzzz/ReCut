"""Local, shot-only evidence for resuming a manually drawn mask.

The reference is always the user's original selection. Failed matches never
update it. A return and a verified absence are two different decisions.
"""
from __future__ import annotations

import cv2
import numpy as np

from .faces import _MODELS, _SFACE, _YUNET, _unit


def _bounded(xy, size, dims):
    if np.any(size > dims) or np.any(size < 8):
        return None
    clipped = np.clip(xy, 0, dims-size)
    if np.any(np.abs(clipped-xy) > .28*size):
        return None
    return np.concatenate((clipped/dims, size/dims)).round(6).tolist()


class _Portrait:
    """No gallery, thumbnails or persistent biometric features."""
    def __init__(self, image, rect):
        self.dims = np.array(image.shape[1::-1])
        self.detector = cv2.FaceDetectorYN.create(str(_MODELS/_YUNET), "",
                                                  tuple(map(int,self.dims)), .84, .3, 600)
        origin, size = rect.reshape(2, 2)
        choices = []
        for face in self._faces(image):
            left, wh = face[:4].reshape(2, 2)
            center = left + .5*wh
            overlap = np.minimum(left+wh, origin+size) - np.maximum(left, origin)
            if (np.all(center >= origin) and np.all(center <= origin+size)
                    and np.maximum(overlap, 0).prod() >= .55*wh.prod()):
                choices.append(face)
        self.valid = len(choices) == 1
        self.ambiguous = len(choices) > 1
        if self.valid:
            self.encoder = cv2.FaceRecognizerSF.create(str(_MODELS/_SFACE), "")
            face = choices[0]
            self.reference = self._vector(image, face)
            self.offset = origin - face[:2]
            self.size = size
            self.face_area = float(face[2]*face[3])

    def _faces(self, image):
        _, faces = self.detector.detect(image)
        if faces is None:
            return []
        return [f for f in faces if np.isfinite(f).all() and min(f[2:4]) >= 26
                and np.max(np.abs(f[:14])) <= 2*max(self.dims)]

    def _vector(self, frame, face):
        crop = self.encoder.alignCrop(frame, face)
        return _unit(self.encoder.feature(crop).reshape(-1))

    def find(self, frame):
        faces = self._faces(frame)
        # Never ignore a possible competing match in a crowded scene just
        # because it falls beyond our per-frame feature extraction budget.
        if not faces or len(faces) > 12:
            return None
        matches = [(float(self.reference @ self._vector(frame, f)), f) for f in faces]
        if not all(np.isfinite(score) for score, _ in matches):
            return None
        matches.sort(reverse=True, key=lambda pair:pair[0])
        if matches[0][0] < .58:
            return None
        if len(matches)>1 and matches[0][0]-matches[1][0] < .12:
            return None
        face = matches[0][1]
        scale = np.sqrt(float(face[2]*face[3])/self.face_area)
        if .5 <= scale <= 2:
            return _bounded(face[:2]+scale*self.offset, scale*self.size, self.dims)
        return None


class _Texture:
    """Only a sharp, distinctive, unique pattern can act as a non-face reference."""
    def __init__(self, image, rect):
        self.dims = np.array(image.shape[1::-1])
        xy, self.size = rect.reshape(2, 2)
        left, top = np.rint(xy+.08*self.size).astype(int)
        right, bottom = np.rint(xy+.92*self.size).astype(int)
        self.offset = xy - (left, top)
        self.rgb = image[top:bottom, left:right]
        self.valid = False
        if min(self.rgb.shape[:2]) < 14:
            return
        self.patch = cv2.cvtColor(self.rgb, cv2.COLOR_BGR2GRAY)
        if self.patch.std() < 12:
            return
        points = cv2.goodFeaturesToTrack(self.patch, 30, .025, max(2., .05*min(self.size)))
        if points is None or len(points) < 6 or np.any(np.ptp(points[:,0], axis=0)<.3*self.size):
            return
        self.valid = self.find(image) is not None

    def find(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scores = cv2.matchTemplate(gray, self.patch, cv2.TM_CCOEFF_NORMED)
        _, best, _, (x, y) = cv2.minMaxLoc(scores)
        if best < .85:
            return None
        r = max(3, int(.12*min(self.size)))
        scores[max(0,y-r):y+r+1, max(0,x-r):x+r+1] = -1
        if scores.max() > best-.09:
            return None
        h, w = self.patch.shape
        if cv2.absdiff(self.rgb, frame[y:y+h,x:x+w]).mean() > 29:
            return None
        return _bounded(self.offset + (x,y), self.size, self.dims)


class Reference:
    def __init__(self, image, box):
        self.shape = image.shape
        self.portrait = False
        rect = np.array(box)*np.array(image.shape[1::-1]*2)
        self.matcher = None
        if min(rect[2:]) >= 22 and (_MODELS/_YUNET).is_file() and (_MODELS/_SFACE).is_file():
            try:
                candidate = _Portrait(image, rect)
                if candidate.ambiguous:
                    return
                if candidate.valid:
                    self.matcher, self.portrait = candidate, True
                    return
            except (cv2.error, AttributeError):
                pass
        pattern = _Texture(image, rect)
        if pattern.valid:
            self.matcher = pattern


def _edge(rows):
    """The last rectangle must approach the boundary with sustained motion."""
    if len(rows)<3:
        return None
    # A partly clipped face may have a changing estimated width while its
    # outer edge is pinned to zero for several frames before it moves inward.
    data = np.asarray(rows[-16:])[:,1:]
    xy, wh = data[:,:2], data[:,2:]
    gaps = np.column_stack((xy, 1.-xy-wh)) / np.tile(wh, (1,2))
    for side in np.argsort(gaps[-1]):
        trail = gaps[:,side]
        travel = trail[0]-trail[-1]
        if (trail[-1] <= .24 and travel >= .075
                and np.sum(np.diff(trail)<-.008) >= 2 and np.diff(trail).max()<.09):
            return int(side)
    return None


def _edge_box(row, side):
    # Keep the edge covered while the target is only partially visible.
    xy, size = np.asarray(row[1:]).reshape(2,2).copy()
    xy -= size*.18
    size = np.minimum(1., size*1.36)
    xy = np.clip(xy, 0., 1.-size)
    axis = side % 2
    xy[axis] = 0. if side < 2 else 1.-size[axis]
    return np.concatenate((xy,size)).round(6).tolist()


def _region(image, row, side):
    x, y, w, h = _edge_box(row,side)
    height, width = image.shape[:2]
    crop = image[round(y*height):round((y+h)*height), round(x*width):round((x+w)*width)]
    return cv2.resize(crop, (16,16), interpolation=cv2.INTER_AREA)


def _passed(rows, side, boundary, quiet):
    """A person pausing while half visible also makes a quiet edge.

    Allow enough observed travel to clear the selected area. A sudden exit
    against a completely plain background can be verified directly.
    """
    times, x, y, w, h = np.array(rows[-16:]).T
    edge = (x,y,1.-x-w,1.-y-h)[side]
    axis = (w,h)[side % 2]
    movement = -np.diff(edge)/np.median(axis)
    moving = movement>.008
    if moving.sum()>=2:
        speeds = movement[moving]/np.abs(np.diff(times)[moving])
        contact = np.flatnonzero(moving)[-1]+1
        if abs(times[contact]-boundary)*np.median(speeds) >= .9:
            return True
    return np.max(quiet.std(axis=(0,1))) < 4.


def quiet_edges(times, windows):
    """Return the one quiet [start,end) in two changing border windows.

    windows[i] contains two 16x16 BGR crops of the same frame. The first
    reference still contains the outgoing target, the last the returning one.
    This signal requires separately established exit and return motion.
    """
    if len(times)<5:
        return None
    views = np.asarray(windows,dtype=np.int16)
    changed = (np.abs(views[:,0]-views[0,0]).mean((1,2,3))>12) & (
               np.abs(views[:,1]-views[-1,1]).mean((1,2,3))>12)
    delta = np.abs(np.diff(views,axis=0))
    stable = (delta.mean((2,3,4)).max(1)<2.2) & ((delta>12).mean((2,3,4)).max(1)<.035)
    quiet = stable & changed[:-1] & changed[1:]
    edges = np.flatnonzero(np.diff(np.r_[False,quiet,False]))
    candidates = [[times[i],times[j+1]] for i,j in edges.reshape(-1,2)
                  if j-i>=2 and times[j+1]-times[i]>=.1]
    if len(candidates)!=1:
        return None
    start, end = candidates[0]
    if start-times[0]>1.25 or times[-1]-end>1.25:
        return None
    return [start,end]


class Search:
    """Hold a bounded amount of exit evidence and require repeated agreement."""
    def __init__(self, reference, history, last_image):
        self.reference = reference
        self.history = history[-6:]
        self.side = _edge(history)
        self.samples = []
        if self.side is not None:
            self.samples.append((history[-1][0], self._small(last_image)))
        self.pending = []
        self.conflict = False
        self.last_try = -1.
        self.scene = cv2.resize(last_image, (48,36), interpolation=cv2.INTER_AREA)
        self.finished = reference.matcher is None

    @staticmethod
    def _small(frame):
        return cv2.resize(frame, (128,96), interpolation=cv2.INTER_AREA)

    def step(self, t, frame):
        if self.finished or frame.shape != self.reference.shape:
            self.finished = True
            return False
        scene = cv2.resize(frame, (48,36), interpolation=cv2.INTER_AREA)
        if cv2.absdiff(scene,self.scene).mean() > 49:
            self.finished = True  # Never bridge a cut into a different event.
            return False
        self.scene = scene
        if self.side is not None:
            if len(self.samples)<480:
                self.samples.append((t, self._small(frame)))
            else:
                self.side = None
                self.samples.clear()
        if self.reference.portrait and not self.pending and t-self.last_try < .075:
            return False
        self.last_try = t
        try:
            match = self.reference.matcher.find(frame)
        except cv2.error:
            match = None
        if match is None:
            self.pending.clear()
            if not self.reference.portrait and self.side is None:
                # A different textured object occupying the same position is
                # a stronger identity conflict than an empty background.
                _,x,y,w,h = self.history[-1]
                a,b = frame.shape[1::-1]
                region = frame[round((y+.18*h)*b):round((y+.82*h)*b),
                               round((x+.18*w)*a):round((x+.82*w)*a)]
                if region.size and cv2.cvtColor(region,cv2.COLOR_BGR2GRAY).std() > 19:
                    self.conflict = True
            return False
        if self.pending:
            prev = np.array(self.pending[-1][1:])
            if np.any(np.abs(np.asarray(match)-prev) > np.tile(prev[2:],2)*.48):
                self.pending.clear()
        self.pending.append([t,*match])
        if self.side is not None:
            # Some faces remain detectable as they disappear. Wait for
            # inward motion rather than treating those as a new entrance.
            if len(self.pending)<5:
                return False
            if t-self.pending[0][0] < .48 and _edge(self.pending[::-1]) is None:
                return False
        return len(self.pending)>=3 and (not self.conflict or t-self.pending[0][0] >= .4)

    def absence(self):
        """Require exit, return and a changed, quiet background at BOTH edges."""
        incoming = _edge(self.pending[::-1])
        if self.side is None or incoming is None:
            return None
        last, first = self.history[-1], self.pending[0]
        times, windows = [], []
        for t, small in self.samples:
            if t > first[0]:
                break
            times.append(t)
            windows.append(np.stack((_region(small,last,self.side),_region(small,first,incoming))))
        if len(times) < 5:
            return None
        interval = quiet_edges(times,windows)
        if interval is None:
            return None
        clear = windows[times.index(interval[0])]
        if (not _passed(self.history,self.side,interval[0],clear[0])
                or not _passed(self.pending[::-1],incoming,interval[1],clear[1])):
            return None
        return interval, _edge_box(last,self.side), _edge_box(first,incoming)
