"""Short, conservative extensions of small-head tracks in source pixels."""
import cv2
import numpy as np


_LIMIT = 25  # 10 Hz ticks, per endpoint


def _frames(video, ticks, scale):
    # Decode one contiguous range, including substeps for fast camera motion.
    indices = [round(t * scale) for t in ticks]
    wanted = set(indices)
    if not video.set(cv2.CAP_PROP_POS_FRAMES, min(indices)):
        return
    reverse = indices[0] > indices[-1]
    stack = []
    for n in range(min(indices), max(indices) + 1):
        if not video.grab():
            return
        if n not in wanted:
            continue
        ok, frame = video.retrieve()
        if not ok:
            return
        gray = cv2.cvtColor(cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        if reverse:
            stack.append(gray)
        else:
            yield gray
    while stack:
        yield stack.pop()


def _step(a, b, center, offsets, window):
    # Local pyramidal LK. Reject inconsistent returns and split motion.
    x, y = map(int, center)
    pad = max(68, window * 4)
    ox, oy = max(0, x - pad), max(0, y - pad)
    a, b = a[oy:y + pad, ox:x + pad], b[oy:y + pad, ox:x + pad]
    points = (center + offsets - (ox, oy)).astype(np.float32)
    params = dict(winSize=(window, window), maxLevel=2)
    after, ok, error = cv2.calcOpticalFlowPyrLK(a, b, points, None, **params)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(b, a, after, None, **params)
    valid = ((ok & rev).ravel() != 0) & (error.ravel() < 24)
    valid &= np.linalg.norm(back - points, axis=1) < 1.4
    moves = (after - points)[valid]
    if len(moves) < 5:
        return None
    step = np.median(moves, axis=0)
    same = np.linalg.norm(moves - step, axis=1) < 1.8
    if same.sum() < max(5, .65 * len(moves)) or np.linalg.norm(step) > max(15, window):
        return None
    return center + np.median(moves[same], axis=0), int(same.sum())


def _follow(video, entry, stop, direction):
    i, q = entry
    _, x, y, w, h = q[:5]
    fps = video.get(cv2.CAP_PROP_FPS)
    if stop == i or not (10 <= fps <= 120 and 6 <= min(w, h) <= max(w, h) <= 48):
        return
    rate = min(3, int(fps / 10))
    ticks = range(i * rate, stop * rate + direction, direction)
    frames = _frames(video, ticks, fps / (10 * rate))
    previous = next(frames, None)
    if previous is None:
        return
    rows, cols = previous.shape
    if not (0 <= x < cols and 0 <= y < rows):
        return
    center = np.array([x, y], dtype=np.float32)
    size = (round(w), round(h))
    anchor = prior = cv2.getRectSubPix(previous, size, tuple(center))
    if anchor.std() < 8:
        return
    window = max(11, min(23, int(min(w, h)) | 1))
    grid = np.linspace(-.32, .32, 5)
    offsets = np.array([(u * w, v * h) for u in grid for v in grid], dtype=np.float32)
    for t, current in zip(ticks[1:], frames):
        result = _step(previous, current, center, offsets, window)
        if result is None:
            return
        center, support = result
        if not (.45 * w <= center[0] < cols - .45 * w and .45 * h <= center[1] < rows - .45 * h):
            return
        # Check the fixed endpoint as well as the preceding substep to bound drift.
        patch = cv2.getRectSubPix(current, size, tuple(center))
        fixed = cv2.matchTemplate(patch, anchor, cv2.TM_CCOEFF_NORMED).item()
        local = cv2.matchTemplate(patch, prior, cv2.TM_CCOEFF_NORMED).item()
        if fixed < .55 or local < .70 or cv2.absdiff(prior, patch).mean() > 40:
            return
        if t % rate == 0:
            item = list(q)
            item[1:3] = map(float, center)
            yield t // rate, tuple(item) if isinstance(q, tuple) else item
        # A partial occlusion can support a last box but cannot start another step.
        if support < 10 or fixed < .65:
            return
        previous, prior = current, patch


def extend(source, path, lo, hi):
    """Extend a sorted contiguous 10 Hz path inside [lo, hi), leaving input intact."""
    if not path or hi <= lo:
        return list(path)
    first, last = path[0][0], path[-1][0]
    start = max(0, lo, first - _LIMIT)
    stop = min(hi - 1, last + _LIMIT)
    if start >= first and stop <= last:
        return list(path)
    video = cv2.VideoCapture(str(source))
    try:
        if not video.isOpened():
            return list(path)
        left = list(_follow(video, path[0], start, -1)) if start < first < hi else []
        right = list(_follow(video, path[-1], stop, 1)) if lo <= last < stop else []
        return left[::-1] + list(path) + right
    except cv2.error:
        return list(path)
    finally:
        video.release()
