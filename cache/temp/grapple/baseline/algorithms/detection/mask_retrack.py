"""Follow one user-drawn region forward. Only a verified local match may resume it."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from .mask_reentry import Reference, Search


_MAX_ROWS = 30000
_ERROR = "无法读取指定位置的预览视频，请重新选择画面"
_LIMIT = "本次跟踪超过 30000 个位置，请缩短镜头后重试"
_LK = dict(winSize=(19, 19), maxLevel=3,
           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .025))


def _read(cap):
    ok, frame = cap.read()
    if not ok:
        return None
    t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
    if not math.isfinite(t):
        raise ValueError(_ERROR)
    return round(t, 6), frame


def _seek(cap, target, fps):
    # Match the editor's sample-and-hold clock even when seeking rounds up or
    # the proxy has a variable frame rate. Keep only one decoded frame ahead.
    for lead in (1/fps, .5):
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0., target-lead)*1000)
        ahead = _read(cap)
        if ahead is not None and ahead[0] <= target:
            break
    else:
        raise ValueError(_ERROR)
    for _ in range(128):
        current, ahead = ahead, _read(cap)
        if ahead is None or ahead[0] > target:
            return current, ahead
        if ahead[0] <= current[0]:
            break
    raise ValueError(_ERROR)


def _reduce(frame):
    # Normalized coordinates remain relative to the entire uncropped picture.
    ratio = 720 / max(frame.shape[:2])
    if ratio < 1:
        frame = cv2.resize(frame, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    return frame


def _appearance(frame, box):
    x, y, w, h = box
    region = cv2.getRectSubPix(frame, (max(1, round(.78*w)), max(1, round(.78*h))),
                               (x + w/2 - .5, y + h/2 - .5))
    patch = cv2.resize(region, (24, 24), interpolation=cv2.INTER_AREA)
    shape = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
    shape -= shape.mean()
    return patch, shape / max(1., float(np.linalg.norm(shape)))


def _flow(prev, gray, box):
    """Bidirectional local corners and a robust similarity transform."""
    origin, size = box.reshape(2, 2)
    center = origin + .5*size
    left, top = np.rint(origin + size*.08).astype(int)
    right, bottom = np.rint(origin + size*.92).astype(int)
    roi = prev[top:bottom, left:right]
    if min(roi.shape) < 7:
        return None
    points = cv2.goodFeaturesToTrack(roi, 72, .012, max(2., min(size)*.046), blockSize=3)
    if points is None or len(points) < 4:
        return None
    points = points.reshape(-1, 2)
    points += (left, top)
    # Prefer features on the subject to corners in the surrounding room.
    points = points[np.sum(((points-center)/size)**2, axis=1) < .425**2]
    if len(points) < 4:
        return None
    dst, ok, error = cv2.calcOpticalFlowPyrLK(prev, gray, points, None, **_LK)
    if dst is None:
        return None
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, prev, dst, None, **_LK)
    if back is None:
        return None
    good = ((ok.ravel() != 0) & (reverse.ravel() != 0) & (error.ravel() < 30.) &
            (np.linalg.norm(back-points, axis=1) < 1.7))
    minimum = max(4, math.ceil(.4*len(points)))
    if good.sum() < minimum:
        return None
    src, dst = points[good], dst[good]
    transform, keep = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=np.clip(.02*min(size), 1.5, 3.),
        maxIters=60, confidence=.98, refineIters=5)
    if transform is None or not np.isfinite(transform).all() or keep.sum() < minimum:
        return None
    extent = np.ptp(src[keep.ravel().astype(bool)], axis=0) / size
    if min(extent) < .09 or max(extent) < .22:
        return None
    scale = math.hypot(*transform[:, 0])
    if not .82 <= scale <= 1.22 or transform[0, 0] < .94*scale:
        return None
    moved = transform[:, :2] @ center + transform[:, 2]
    if np.linalg.norm((moved-center)/size) > .52:
        return None
    # Don't amplify small local scale changes from e.g. a moving mouth.
    factor = np.clip(scale, .91, 1.1) if min(extent) >= .21 else 1.
    return np.concatenate((moved - factor*size*.5, factor*size))


def _nearby(prev, gray, box):
    """Sparse features can still support an unambiguous local template match."""
    x, y, w, h = box
    l, r = round(x+.10*w), round(x+.90*w)
    t, b = round(y+.10*h), round(y+.90*h)
    patch = prev[t:b, l:r]
    if min(patch.shape) < 7 or patch.std() < 6:
        return None
    d = min(32, max(4, round(.28*min(w, h))))
    u, v = max(0, l-d), max(0, t-d)
    score = cv2.matchTemplate(gray[v:b+d, u:r+d], patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, (i, j) = cv2.minMaxLoc(score)
    if best < .80:
        return None
    radius = max(2, round(.08*min(w, h)))
    score[max(0,j-radius):j+radius+1, max(0,i-radius):i+radius+1] = -1
    if score.max() > best-.045:
        return None
    return box + (u+i-l, v+j-t, 0., 0.)


class _Follower:
    def __init__(self, frame, box):
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.scene = cv2.resize(frame, (48, 36), interpolation=cv2.INTER_AREA)
        self.dims = np.array(self.gray.shape[::-1]*2, dtype=float)
        self.box = np.asarray(box, dtype=float) * self.dims
        self.initial = self.box[2:].copy()
        self.first, self.last = _appearance(frame, self.box)
        self.previous_patch = self.first

    def step(self, frame):
        if frame.shape[:2] != self.gray.shape or min(self.box[2:]) < 9:
            return None
        scene = cv2.resize(frame, (48, 36), interpolation=cv2.INTER_AREA)
        if cv2.absdiff(scene, self.scene).mean() > 49:
            return None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        candidate = _flow(self.gray, gray, self.box)
        if candidate is None:
            candidate = _nearby(self.gray, gray, self.box)
        if candidate is None:
            return None
        size = candidate[2:]
        if (np.any(size > self.dims[:2]) or np.any(size < .4*self.initial)
                or np.any(size > 2.4*self.initial)):
            return None
        # At the boundary hold the mask inside the picture, never shrink its
        # visible area. Stop if motion would carry the target out of view.
        bounded = np.clip(candidate[:2], 0., self.dims[:2]-size)
        # Repeatedly pinning a departing box to the border would erase the
        # very outward motion we need to distinguish an exit from occlusion.
        if np.any(abs(bounded-candidate[:2]) > np.maximum(1., .025*size)):
            return None
        candidate[:2] = bounded
        patch, shape = _appearance(frame, candidate)
        # Check both short-term structure and the original target's colors.
        # After a failed step, only a separate search against the seed can resume.
        if (np.sum(shape*self.last) < .36 or cv2.absdiff(patch, self.first).mean() > 63
                or cv2.absdiff(patch, self.previous_patch).mean() > 40):
            return None
        self.box, self.gray, self.scene = candidate, gray, scene
        self.last, self.previous_patch = shape, patch
        return (candidate/self.dims).round(6).tolist()


def _switch(path, t, box):
    # FFmpeg uses microsecond intervals. Never slide between different
    # positions while the person is unseen, or zoom out a frame too early.
    hold = round(t - .000001, 6)
    if hold > path[-1][0]:
        path.append([hold, *path[-1][1:]])
    path.append([t, *box])


def _cover(path, lost, length):
    _switch(path, lost, [0., 0., 1., 1.])
    if length > lost:
        path.append([length, 0., 0., 1., 1.])


def _resume(path, search, lost, absent):
    first = search.pending[0]
    resume = first[0]
    away = search.absence()
    if away is not None:
        span, outgoing, incoming = away
        absent.append(span)
        _switch(path, lost, outgoing)
        resume = span[1]
        if resume < first[0]:
            _switch(path, resume, incoming)
    elif lost < resume:
        _switch(path, lost, [0., 0., 1., 1.])
    _switch(path, first[0], first[1:])
    path.extend(search.pending[1:])
    return resume


def track(proxy: Path, start: float, end: float, at: float, box: list[float], progress) -> dict:
    """Start on the displayed frame. All returned times are relative to the shot."""
    def number(n):
        return type(n) in (float, int) and abs(n) <= 1e9 and math.isfinite(n)

    if not all(map(number, (start, end, at))) or not (0 <= start < end and 0 <= at < round(end-start, 6)):
        raise ValueError("跟踪时间超出镜头范围")
    if (not isinstance(box, (list, tuple)) or len(box) != 4 or not all(map(number, box))
            or min(box[:2]) < 0 or min(box[2:]) <= .00001 or max(box[2:]) > 1.
            or box[0]+box[2] > 1.000001 or box[1]+box[3] > 1.000001):
        raise ValueError("请在画面内框选要跟踪的区域")
    if not proxy.is_file() or proxy.is_symlink():
        raise ValueError(_ERROR)
    length = round(end-start, 6)
    progress(0., "正在定位手动画框的起始帧")
    cap = cv2.VideoCapture(str(proxy), cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_N_THREADS, 2, cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 2000,
        cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000])
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if (not cap.isOpened() or not 0 < fps <= 240 or
                not 0 < cap.get(cv2.CAP_PROP_FRAME_WIDTH)*cap.get(cv2.CAP_PROP_FRAME_HEIGHT) <= 4096**2):
            raise ValueError(_ERROR)
        target = min(round(start+at, 6), end-.000001)
        (stamp, frame), ahead = _seek(cap, target, fps)
        first = max(0., round(stamp-start, 6))
        path = [[first, *box]]
        seed = last_frame = _reduce(frame)
        follower = _Follower(seed, box)
        lost = search = reference = None
        history, resumed, absent = path.copy(), [], []
        decoded, previous = 1, first
        progress(.02, "正在跟踪框选区域")
        while ahead is not None and ahead[0] < end:
            stamp, frame = ahead
            t = round(stamp-start, 6)
            if t <= previous:
                raise ValueError(_ERROR)
            previous = t
            if decoded >= _MAX_ROWS or len(path) >= _MAX_ROWS:
                raise ValueError(_LIMIT)
            decoded += 1
            frame = _reduce(frame)
            if search is None:
                current = follower.step(frame)
                if current is None:
                    lost = t
                    reference = reference or Reference(seed, box)
                    search = Search(reference, history, last_frame)
                else:
                    path.append([t, *current])
                    history = history[-5:] + [path[-1]]
            if search is not None:
                if search.step(t, frame):
                    resumed.append(_resume(path, search, lost, absent))
                    history = search.pending[-6:]
                    follower = _Follower(frame, history[-1][1:])
                    lost = search = None
                elif search.finished:
                    break
            last_frame = frame
            if decoded % 5 == 0:
                label = "正在核对人物是否回到画面" if search else "正在跟踪框选区域"
                progress(.02+.96*(t-first)/(length-first), f"{label} · {decoded} 帧")
            ahead = _read(cap)
        if lost is None and ahead is None and length-path[-1][0] > 1.8/fps:
            # Unexpected decoder EOF must not expose the unread tail.
            lost = round(path[-1][0] + 1/fps, 6)
        if lost is not None:
            _cover(path, lost, length)
        if len(path) > _MAX_ROWS:
            raise ValueError(_LIMIT)
    except cv2.error:
        raise ValueError(_ERROR) from None
    finally:
        cap.release()
    progress(1., "轨迹中断，后续画面已整屏遮挡" if lost is not None else "已跟踪到本镜头结束")
    result = dict(start=first, path=path, lost=lost)
    if resumed:
        result["resumed"] = resumed
    if absent:
        result["absent"] = absent
    return result
