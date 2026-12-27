"""Opaque moving artwork, soft masks and mixed styles on FFmpeg-selected frames."""
from bisect import bisect_right
import math
from pathlib import Path
import subprocess
import tempfile

import cv2
import numpy as np


def validate(styles, count, local):
    if not count or not isinstance(styles, list) or len(styles) != count:
        raise ValueError("每条打码轨迹需要对应一种样式")
    result = []
    for style in styles:
        kind = style.get("kind") if isinstance(style, dict) else None
        if kind in ("pixel", "coarse", "blur") and set(style) <= {"kind", "strength"}:
            strength = style.get("strength", 100)
            if type(strength) is not int or not 60 <= strength <= 200:
                raise ValueError("打码强度应为 60 到 200 的整数")
            result.append(dict(kind=kind, strength=strength))
        elif kind == "black" and set(style) == {"kind"}:
            result.append(dict(kind=kind))
        elif kind == "image" and set(style) == {"kind", "path"}:
            name = style["path"]
            if not isinstance(name, str) or not Path(name).is_absolute():
                raise ValueError("打码图片路径无效")
            path = local(name)
            if path.suffix.lower() != ".png" or not path.is_file():
                raise ValueError("打码图片不可用，请重新选择")
            result.append(dict(kind=kind, path=path))
        else:
            raise ValueError("打码样式无效")
    return result


def validate_widths(profiles, count, length):
    """Accept one ordered, shot-local width history per mask, starting at zero."""
    if not count or not isinstance(profiles, list) or len(profiles) != count:
        raise ValueError("打码宽度记录与轨迹数量不符")
    result = []
    for profile in profiles:
        if not isinstance(profile, list) or not profile:
            raise ValueError("打码宽度记录不能为空")
        steps = []
        for row in profile:
            if (not isinstance(row, (list, tuple)) or len(row) != 2
                    or not all(type(v) in (float, int) for v in row)):
                raise ValueError("打码宽度记录需要时间和宽度")
            t, width = row
            if not (0 <= t <= length + 1e-9 and 0 < width <= 1):
                raise ValueError("打码宽度或时间超出范围")
            if (not steps and t != 0) or (steps and round(t, 6) <= steps[-1][0]):
                raise ValueError("打码宽度记录须从零开始且时间严格递增")
            steps.append((round(t, 6), width))
        result.append(steps)
    return result


def validate_absent(intervals, count, length):
    """Validate per-mask absences on the same microsecond clock as the path."""
    if not count or not isinstance(intervals, list) or len(intervals) != count:
        raise ValueError("离开画面的时段与打码轨迹数量不符")
    result = []
    for ranges in intervals:
        if not isinstance(ranges, list):
            raise ValueError("离开画面的时段必须是列表")
        gaps = []
        previous = 0.
        for row in ranges:
            if (not isinstance(row, (list, tuple)) or len(row) != 2
                    or not all(type(v) in (float, int) for v in row)):
                raise ValueError("离开画面的时段需要起止时间")
            a, b = row
            if not previous <= a < b <= length + 1e-9:
                raise ValueError("离开画面的时段必须按顺序排列，不能重叠或超出镜头")
            previous = b
            a, b = round(a, 6), round(b, 6)
            if a >= b:
                raise ValueError("离开画面的时段过短")
            if gaps and gaps[-1][1] == a:
                gaps[-1] = (gaps[-1][0], b)
            else:
                gaps.append((a, b))
        if gaps == [(0., round(length, 6))]:
            raise ValueError("不能在整个镜头内停用打码轨迹")
        result.append(gaps)
    return result


def _load(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    if not data.size or data[:8].tobytes() != b"\x89PNG\r\n\x1a\n":
        raise ValueError("打码图片不是有效的 PNG")
    art = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if art is None or art.dtype != np.uint8:
        raise ValueError("打码图片解码失败")
    if art.ndim == 2:
        return cv2.cvtColor(art, cv2.COLOR_GRAY2BGR)
    if art.shape[2] == 4 and np.all(art[:, :, 3] == 255):
        return cv2.cvtColor(art, cv2.COLOR_BGRA2BGR)
    if art.shape[2] != 3:
        raise ValueError("打码图片必须完全不透明")
    return art


def _cover(art, w, h):
    """Center-crop directly at output size, even for extreme aspect ratios."""
    ih, iw = art.shape[:2]
    scale = min(iw/w, ih/h)
    inverse = np.array([[scale, 0., (iw-1-(w-1)*scale)/2],
                        [0., scale, (ih-1-(h-1)*scale)/2]])
    return cv2.warpAffine(art, inverse, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


def _grid(image, block):
    """Downsample complete cells and partial edge strips separately."""
    h, w = image.shape[:2]
    grid = np.empty((math.ceil(h/block), math.ceil(w/block), 3), np.uint8)

    def bands(n):
        full, partial = divmod(n, block)
        if full:
            yield slice(0, full*block), slice(0, full)
        if partial:
            yield slice(full*block, n), slice(full, full+1)

    for y, row in bands(h):
        for x, col in bands(w):
            area = grid[row, col]
            area[:] = cv2.resize(image[y, x], area.shape[1::-1], interpolation=cv2.INTER_AREA)
    return grid


def _box(path, t, w, h):
    i = max(0, bisect_right(path, t, key=lambda row: row[0])-1)
    a, b = path[i], path[min(i+1, len(path)-1)]
    f = (t-a[0])/(b[0]-a[0]) if b[0] > a[0] else 0.
    x, y, r, d = (u+(v-u)*f for u, v in zip(a[1:], b[1:]))
    return (2*math.floor(x*w/2), 2*math.floor(y*h/2),
            min(w, 2*math.ceil(r*w/2)), min(h, 2*math.ceil(d*h/2)))


def _paint(view, t, layers, shown):
    h, w = view.shape[:2]
    # Grid size switches on a selected frame. Never interpolate it backwards
    # from a new region, or use another person's new size for an untouched path.
    active = []
    for i, (path, kind, steps, art, gaps) in enumerate(layers):
        # At the exact return timestamp the same trajectory becomes active
        # again. Preserve every other layer and its original draw order.
        k = bisect_right(gaps, t, key=lambda row: row[0])-1
        if k >= 0 and t < gaps[k][1]:
            continue
        shown[i] = True
        block = steps[bisect_right(steps, t, key=lambda p: p[0])-1][1] if steps else None
        active.append((path, kind, block, art))
    # Compute every grid from untouched picture data. Later opaque layers win
    # overlaps without feeding images or fill colors into other pixel averages.
    grids = {b: _grid(view, b) for b in {b for _, _, b, _ in active if b}}
    for path, kind, block, art in active:
        x, y, r, d = _box(path, t, w, h)
        area = view[y:d, x:r]
        if kind == "black":
            area[:] = (34, 25, 23)
        elif kind == "image":
            area[:] = _cover(art, r-x, d-y)
        elif kind == "blur":
            # Soften only the coarse color grid. No original face detail is
            # blended back, including near the edges of the moving rectangle.
            grid = grids[block]
            inverse = np.array([[1/block, 0., (x+.5)/block-.5],
                                [0., 1/block, (y+.5)/block-.5]])
            area[:] = cv2.warpAffine(grid, inverse, (r-x, d-y),
                                     flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
        else:
            area[:] = grids[block][np.arange(y, d)[:, None]//block, np.arange(x, r)//block]


def render(item, media, width, height, count, source_args, output_args, update):
    """Use the demuxed source timestamp for each emitted picture, even after FPS
    conversion, retiming and repeated final frames. Never guess a missing PTS.
    """
    from algorithms.video import engine
    fw = min(width, height*media.width/media.height)
    fh = min(height, width*media.height/media.width)
    w, h = 2*(int(fw+.5)//2), 2*(int(fh+.5)//2)
    x, y = 2*((width-w)//4), 2*((height-h)//4)
    profiles = item.mosaic_widths
    if profiles is None:
        widest = max(r-l for path in item.mosaic for _, l, _, r, _ in path)
        profiles = [[(0., widest)]] * len(item.mosaic)
    styles = item.mosaic_styles or [{"kind": "pixel", "strength": 100}] * len(item.mosaic)
    absences = item.mosaic_absent or [()] * len(item.mosaic)
    shown = [False] * len(item.mosaic)
    images, layers = {}, []
    for path, style, profile, gaps in zip(item.mosaic, styles, profiles, absences, strict=True):
        kind = style["kind"]
        art, steps = None, []
        if kind == "image":
            key = style["path"]
            if key not in images:
                images[key] = _load(key)
            art = images[key]
        elif kind != "black":
            divisor = 16 if kind == "pixel" else 8
            steps = [(t, max(8, 2*math.ceil(fw*ref*(style["strength"]/100)/divisor)))
                     for t, ref in profile]
        layers.append((path, kind, steps, art, gaps))

    # One raw frame on stdout and one clock record on stderr per packet.
    # Keep stderr exclusively for FFmpeg's machine-readable timing stream.
    decode = [*engine._base(), "-loglevel", "quiet", "-xerror", *source_args,
              "-frames:v", str(count), "-threads:v", "1", "-pix_fmt", "bgr24",
              "-stats_mux_pre", "pipe:2", "-stats_mux_pre_fmt", "{n} {ptsi} {tbi}",
              "-f", "rawvideo", "pipe:1"]
    encode = [*engine._base(), "-loglevel", "error", "-f", "rawvideo",
              "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(engine._FPS),
              "-i", "pipe:0", "-an", *engine._NO_META, *output_args]
    opts = dict(cwd=engine.ROOT, env=engine._child_env(), creationflags=engine._FLAGS)
    frame = np.empty((height, width, 3), np.uint8)
    with tempfile.TemporaryFile(dir=engine.TEMP) as errors, \
         subprocess.Popen(encode, stdin=subprocess.PIPE, stderr=errors, **opts) as encoder, \
         subprocess.Popen(decode, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **opts) as decoder:
        try:
            for i in range(count):
                if decoder.stdout.readinto(frame) != frame.nbytes:
                    raise ValueError("打码画面解码不完整，请检查源视频")
                fields = decoder.stderr.readline(128).split()
                if len(fields) != 3 or int(fields[0]) != i:
                    raise ValueError("打码画面时间戳缺失")
                num, den = map(int, fields[2].split(b"/"))
                t = int(fields[1])*num/den
                if t < 0 or t > item.length+.001:
                    raise ValueError("打码画面时间戳超出镜头范围")
                if item.mosaic_widths is not None or item.mosaic_absent is not None:
                    # Reselection uses consecutive microseconds for the final
                    # old box and the first new one. Match the keyframe clock
                    # before looking up both geometry and block width.
                    t = round(t, 6)
                _paint(frame[y:y+h, x:x+w], t, layers, shown)
                encoder.stdin.write(frame)
                if i % 6 == 0:
                    update(i/count)
            # A small uncovered time range can still contain no sampled frames
            # after retiming. Never silently publish such an entire omission.
            if not all(shown):
                raise ValueError("离开画面的时段覆盖了该轨迹的全部成片帧")
            encoder.stdin.close()
            if decoder.wait() or encoder.wait():
                errors.seek(0)
                raise RuntimeError("打码视频处理失败 " + errors.read(500).decode("utf8", "replace"))
        except BaseException:
            decoder.kill()
            encoder.kill()
            raise
