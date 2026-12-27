"""Recover a moving foreground mask across interval splits in a continuous take.

Face observations anchor a path through head detections. No propagated
identity or appearance descriptor is saved. Only reviewable geometry survives.
"""
from collections import defaultdict
import hashlib
import math
from pathlib import Path
import statistics

import cv2
import numpy as np


_MODEL = Path(__file__).resolve().parents[2] / "models" / "head" / "model.onnx"
_SHA256 = "8dffb3ac35dbad63bb6eabb574baab29b46ab2af7c526d4583d15975fe39cee7"
_HZ = 10
_MAX_SECONDS = 120


def _network():
    import openvino as ov
    from openvino.frontend.onnx import ConversionExtension

    with _MODEL.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != _SHA256:
            raise ValueError("头部模型校验失败")

    # This pinned ONNX uses 2D GridSample(mode=linear, zeros, align_corners=0).
    # OpenVINO 2025.3 calls the equivalent 2D interpolation 'bilinear'.
    def sample(node):
        op = ov.opset9.grid_sample(node.get_input(0), node.get_input(1), {
            "align_corners": False, "mode": "bilinear", "padding_mode": "zeros"})
        return [op.output(0)]

    core = ov.Core()
    core.add_extension(ConversionExtension("GridSample", sample))
    return core.compile_model(str(_MODEL), "CPU", {
        "INFERENCE_NUM_THREADS": 3, "NUM_STREAMS": "1"})


def _shoulders(image, x, y, w, h):
    """Weak colour tie-breaker. Ignore deep shadows and clipped highlights."""
    radius = max(w, h*.8)*.91
    patch = image[max(0,round(y+.46*h)):round(y+1.48*h),
                  max(0,round(x-radius)):round(x+radius)]
    if not patch.size:
        return 0., 0., 0.
    b, g, r = np.moveaxis(patch.astype(np.float32), 2, 0)
    keep = (g > 135) & (g < 246) & (r-b < 60)
    if keep.sum() < 20:
        return 0., 0., 0.
    return float(np.median((r-b)[keep])), float(np.median((g-b)[keep])), float(keep.mean())


def _heads(net, image):
    height, width = image.shape[:2]
    tensor = cv2.resize(image, (640,640))[:,:,::-1].transpose(2,0,1)[None]
    result = net([tensor.astype(np.float32)/255.])
    scores, boxes = result[0].reshape(-1), result[1].reshape(-1,4)
    possible = []
    for i in np.flatnonzero(scores >= .31):
        x,y,w,h = boxes[i]
        if not (0 < x < 1 and 0 < y < 1 and .019 < w < .48 and .04 < h < .65):
            continue
        x,y,w,h = map(float, (x*width, y*height, w*width, h*height))
        if max(w,h) < .069*height:
            continue
        possible.append((float(scores[i]), x,y,w,h, *_shoulders(image,x,y,w,h)))
    return sorted(possible, key=lambda b:-b[4])[:16]


def _observe(net, path, start, end):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        width, height = (round(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or not 0 < width*height <= 640**2:
            return
        if start and not cap.set(cv2.CAP_PROP_POS_MSEC, start*1000):
            return
        total = math.ceil((end-start)*_HZ-1e-5)
        frames = []
        for _ in range(1+math.ceil(120*(end-start))):
            ok, frame = cap.read()
            if not ok:
                break
            stamp = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            t = start + len(frames)/_HZ
            if stamp < t-1e-5:
                continue
            if not math.isfinite(stamp) or stamp >= end or stamp > t+.05:
                break
            frames.append(_heads(net, frame))
            if len(frames) == total:
                return frames, width, height
    finally:
        cap.release()


def _seeds(run):
    # Broad crowd warnings and many fragmented IDs must coincide with
    # repeated direct observations of a moving face in this same take.
    if len(run) < 3 or sum(bool(s.get("distant_group")) for s in run) < 2:
        return {}
    seen = defaultdict(list)
    start, end = run[0]["start"], run[-1]["end"]
    for s in run:
        for pid, times in s.get("observed",{}).items():
            direct = set(times)
            for t,x,y,w,h in s.get("tracks",{}).get(pid,()):
                if t in direct and h >= .06:
                    seen[pid].append((s["start"]+t-start, x+w/2, y+h/2))
    if len(seen) < 12:
        return {}
    return {pid:pts for pid,pts in seen.items() if len(pts) >= 12
            and pts[0][0] <= 2 and pts[-1][0] >= .5*(end-start)
            and max(x for _,x,_ in pts)-min(x for _,x,_ in pts) >= .22}


def _anchors(frames, points, width, height):
    result = {}
    for t,x,y in points:
        i = round(t*_HZ)
        if not 0 <= i < len(frames):
            continue
        choices = [q for q in frames[i] if q[0] > .52 and
                   ((x*width-q[1])/q[3])**2 + ((y*height-q[2])/q[4])**2 < .22]
        if len(choices) == 1:
            result[i] = choices[0]
    return result


def _trace(frames, anchors):
    """Least-cost path. Skip short detector gaps, never a missing face anchor."""
    if (len(anchors) < 10 or min(anchors) > 2*_HZ
            or max(anchors) < .5*(len(frames)-1)):
        return {}
    size = statistics.median(q[4] for q in anchors.values())
    shades = [q for q in anchors.values() if q[7] >= .4]
    if len(shades) < 6:
        return {}
    red, green = (statistics.median(q[j] for q in shades) for j in (5,6))
    stack = []
    last_anchor = 0
    for i, candidates in enumerate(frames):
        layer = []
        for q in candidates:
            confidence,x,y,w,h,c,g,valid = q
            if (not .49*size < h < 1.7*size or not .52 < w/h < 1.75
                    or i in anchors and q != anchors[i]):
                continue
            cost = 2*(.78-confidence) + 2*abs(math.log(h/size)) + 2*max(0,.37-valid)
            cost += min(2., math.hypot((c-red)*.06, (g-green)*.1))
            best = None
            for dt in range(1, min(7,i-last_anchor)+1):
                for prev in stack[-dt]:
                    value,_,prior,_,dx,dy = prev
                    _,u,v,_,b,*_ = prior
                    vx,vy = (x-u)/dt/size, (y-v)/dt/size
                    speed = math.hypot(vx,vy)
                    if speed > 1.35:
                        continue
                    change = math.hypot(vx-dx,vy-dy)/math.sqrt(dt)
                    score = (value + cost + 3*(dt-1) + 3*abs(math.log(h/b))
                             + 2*speed + 2*change + 3*max(0,speed-1))
                    if best is None or score < best[0]:
                        best = (score,prev,q,i,vx,vy)
            if best is not None:
                layer.append(best)
            elif i <= min(2,min(anchors)):
                layer.append((4*i+cost,None,q,i,0.,0.))
        stack.append(layer)
        if i in anchors:
            if not layer:
                return {}
            last_anchor = i
    options = [p for layer in stack[-3:] for p in layer if p[3] >= last_anchor]
    if not options:
        return {}
    prev = min(options, key=lambda p:p[0]+(len(frames)-p[3]-1)*3)
    result = {}
    while prev:
        _,prev,q,i,_,_ = prev
        result[i] = q
    # Require a sustained foreground track, not disconnected short matches.
    if len(result) < .90*len(frames) or not anchors.keys() <= result.keys():
        return {}
    return result


def _geometry(frames, trace, width, height):
    """Pad uncertainty locally. An intermittent detection cannot redirect the path."""
    keys = sorted(trace)
    centers = np.array([trace[i][1:5] for i in keys])
    times = np.arange(len(frames))
    filled = np.column_stack([np.interp(times,keys,col) for col in centers.T])
    boxes = []
    for i,(x,y,w,h) in enumerate(filled):
        nearby = [trace[k][4] for k in range(i-2,i+3) if k in trace]
        if nearby:
            h = max(h,statistics.median(nearby))
        w = max(w,h*.85)
        dx,dy = .63*w,.64*h
        if i not in trace:
            near = [q for q in frames[i] if q[0] > .48 and abs(q[1]-x)<.6*w
                    and abs(q[2]-y)<.6*h and q[4]>.58*h]
            if len(near) == 1:
                q = near[0]
                x,y = .75*q[1]+.25*x, .75*q[2]+.25*y
                h,w = max(h,q[4]),max(w,q[3])
            dx,dy = .78*w,.8*h
        a,b = max(0.,x-dx),max(0.,y-dy)
        c,d = min(width,x+dx),min(height,y+dy)
        boxes.append([a/width,b/height,(c-a)/width,(d-b)/height])
    return np.asarray(boxes)


def _split(run, boxes):
    """Interpolate on both sides of each internal 8-second boundary."""
    start = run[0]["start"]
    result = {}
    for s in run:
        a,b = s["start"]-start,s["end"]-start
        times = [a] + [i/_HZ for i in range(math.floor(a*_HZ)+1,math.ceil(b*_HZ))
                       if a+1e-6 < i/_HZ < b-1e-6] + [b]
        t = np.array(times)*_HZ
        xywh = [np.interp(t,np.arange(len(boxes)),col) for col in boxes.T]
        result[s["id"]] = np.column_stack([np.asarray(times)-a,*xywh]).round(6).tolist()
    return result


def _runs(shots):
    run = []
    for s in shots:
        eligible = (s["role"] == "main" and not s.get("view",{}).get("cuts")
                    and s["end"] > s["start"])
        if run and (not eligible or s["video"] != run[-1]["video"]
                    or s.get("cut") != "interval" or abs(s["start"]-run[-1]["end"]) > 1e-5):
            yield run
            run = []
        if eligible:
            run.append(s)
    if run:
        yield run


def prepare(doc, folder, progress):
    """Optional import pass on fragmented continuous takes. Fail closed."""
    from .mask_links import _local
    net = None
    remaining = _MAX_SECONDS
    videos = {v["id"]:v for v in doc["videos"]}
    for run in _runs(doc["shots"]):
        start, end = run[0]["start"],run[-1]["end"]
        if end-start > remaining:
            continue
        seeds = _seeds(run)
        if not seeds:
            continue
        video = videos[run[0]["video"]]
        file = _local(folder.resolve(),video.get("proxy"),r"proxy/[A-Za-z0-9_-]+\.mp4")
        if not file:
            continue
        progress(.999,"复核快速运动和交叉遮挡")
        try:
            if net is None:
                net = _network()
            observed = _observe(net,file[0],start,end)
        except (OSError,RuntimeError,ValueError,ImportError,cv2.error):
            return
        remaining -= end-start
        if observed is None:
            continue
        frames,width,height = observed
        for pid,points in seeds.items():
            anchors = _anchors(frames,points,width,height)
            trace = _trace(frames,anchors)
            if not trace:
                continue
            boxes = _geometry(frames,trace,width,height)
            paths = _split(run,boxes)
            for s in run:
                s.setdefault("motion_masks",{})[pid] = paths[s["id"]]

