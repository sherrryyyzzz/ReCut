"""Offline recognition of printed text in decoded output frames.

Decoded characters and reference strings stay in memory. Only a risk category,
person ID, timing, confidence and rectangle leave this module.
"""
from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path

import cv2
import numpy as np

from algorithms.video import engine
from models.ocr.fetch import DET, REC, DICT, FOLDER, verified


_SAMPLE_FPS = 5
_MAX_REGIONS = 64


def _tensor(bgr):
    a = np.ascontiguousarray(bgr.transpose(2, 0, 1)[None], dtype=np.float32)
    a *= 1 / 127.5
    a -= 1.
    return a


def _decode(probs, alphabet):
    """Collapse CTC repeats with index 0 as the blank token."""
    if probs.ndim != 2 or probs.shape[1] != len(alphabet) or not np.isfinite(probs).all():
        raise ValueError("文字识别模型输出异常")
    indices = probs.argmax(axis=1)
    keep = np.flatnonzero((indices != 0) & np.r_[True, indices[1:] != indices[:-1]])
    if not len(keep):
        return "", 0.
    return ("".join(alphabet[i] for i in indices[keep]),
            float(probs[keep, indices[keep]].mean()))


def _regions(values):
    """Extract oriented rectangles from the DB kernel map, before recognition."""
    if values.ndim!=2 or not np.isfinite(values).all():
        raise ValueError("文字定位模型输出异常")
    mask = cv2.dilate((values > .28).astype(np.uint8), np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for poly in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(poly) < 12:
            break
        center, (w, h), angle = cv2.minAreaRect(poly)
        if min(w, h) < 2:
            continue
        x0, y0, width, height = cv2.boundingRect(poly)
        local = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(local,[poly-(x0,y0)],1)
        score = cv2.mean(values[y0:y0+height, x0:x0+width], mask=local)[0]
        if score < .41:
            continue
        # A DB kernel marks the interior. Expand along the fitted axes to include
        # strokes outside it while keeping the region suitable for CTC recognition.
        border = max(2., w*h*.78/(w+h))
        if angle > 45:
            angle -= 90
            w,h = h,w
        theta = np.deg2rad(angle)
        axis = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
        u = axis * (.5*w + border)
        v = np.array([-axis[1], axis[0]]) * (.5*h + border)
        c = np.array(center, dtype=np.float32)
        yield np.array([c-u-v, c+u-v, c+u+v, c-u+v])


def _crop(frame, points):
    w = max(1,round(float(np.linalg.norm(points[1]-points[0]))))
    h = max(1,round(float(np.linalg.norm(points[3]-points[0]))))
    target = np.array([[0,0],[w-1,0],[0,h-1]],np.float32)
    warp = cv2.getAffineTransform(points[[0,1,3]],target)
    crop = cv2.warpAffine(frame,warp,(w,h),borderMode=cv2.BORDER_REPLICATE)
    if h > 1.6*w:
        crop = cv2.rotate(crop,cv2.ROTATE_90_COUNTERCLOCKWISE)
    return crop


class _Reader:
    """One CPU-only inference session for the current export."""
    def __init__(self):
        import openvino as ov
        if not all(verified(name) for name in (DET, REC, DICT)):
            raise ValueError("缺少文字模型或字典，请检查 models/ocr/fetch.py")
        self.alphabet = ["", *(FOLDER/DICT).read_text("utf-8").split("\n"), " "]
        core = ov.Core()
        settings = {"INFERENCE_NUM_THREADS": 2, "NUM_STREAMS": "1",
                    "INFERENCE_PRECISION_HINT": "f32"}
        self.det, self.rec = [core.compile_model(str(FOLDER/name), "CPU", settings)
                             for name in (DET, REC)]
        self.limited = False

    def _recognize(self, crop):
        h,w = crop.shape[:2]
        width = min(960, max(12, math.ceil(w * 48 / h)))
        # A small set of input widths limits dynamic compilation on CPU.
        padded = np.zeros((1,3,48,math.ceil(width/160)*160), np.float32)
        padded[:,:,:,:width] = _tensor(cv2.resize(crop, (width,48)))
        scores = self.rec(padded)[0][0]
        return _decode(scores,self.alphabet)

    def read(self, frame):
        h,w = frame.shape[:2]
        ratio = min(2., 960 / max(h,w))
        tw,th = [max(32,32 * round(n * ratio / 32)) for n in (w,h)]
        values = self.det(_tensor(cv2.resize(frame,(tw,th))))[0][0,0]
        lines = []
        for n,quad in enumerate(_regions(values)):
            if n >= _MAX_REGIONS:
                self.limited = True
                break
            quad *= (w/tw,h/th)
            text, score = self._recognize(_crop(frame,quad))
            if score < .37 or not text.strip():
                continue
            # A little extra margin covers edge strokes and small motion.
            pad = max(3., .14*np.linalg.norm(quad[3]-quad[0]))
            x,y = np.maximum(0., (quad.min(axis=0)-pad)/(w,h))
            r,b = np.minimum(1., (quad.max(axis=0)+pad)/(w,h))
            box = [float(x), float(y), float(r-x), float(b-y)]
            if min(box[2:]) > 0:
                lines.append((text,score,box))
        return lines


_PHONE = re.compile(r"(?<![0-9])(?:\+?86)?1[3-9][0-9]{9}(?![0-9])")
_ID = re.compile(r"(?<![0-9])[1-9][0-9]{5}(?:19|20)[0-9]{2}(?:0[1-9]|1[012])"
                 r"(?:0[1-9]|[12][0-9]|3[01])[0-9]{3}[0-9x](?![0-9])")
_MAIL = re.compile(r"[\w.%+-]+@[\w.-]+\.[a-z]{2,}")
_NUM_LABEL = r"(?:工号|学号|考号|员工编号|员工号|学籍号|证件号|准考证号|studentid|staffid|employeeid|badgeid)"
_NAME_LABEL = r"(?:姓名|真实姓名|名字|name)"
_BADGE = re.compile(_NUM_LABEL + r"[:#]?([a-z0-9]{3,30})")
_PRINTED_NAME = re.compile(_NAME_LABEL + r"[:：]?([\u3400-\u9fff]{2,6}|[a-z]{3,26})$")
_LABEL = re.compile(rf"(?:{_NUM_LABEL}|{_NAME_LABEL})[:#]?")


def _plain(text):
    return "".join(unicodedata.normalize("NFKC",text).casefold().split())


def _key(text):
    return "".join(c for c in _plain(text) if c.isalnum())


def _match(text, terms):
    value = _plain(text)
    key = _key(value)
    matches = {pid: "匹配受限人物的文字关键词" if pid else "匹配工程文字关键词"
               for pid, words in terms.items() if any(w in key for w in words)}
    if matches:
        return matches
    number = re.sub(r"[-()‐‑–—·]", "", value)
    if _MAIL.search(value):
        return {"": "疑似电子邮箱"}
    if _ID.search(number):
        return {"": "疑似身份证号码"}
    if _PHONE.search(number):
        return {"": "疑似手机号码"}
    if any(re.search("[0-9]",m) for m in _BADGE.findall(number)):
        return {"": "疑似工号、学号或证件编号"}
    if _PRINTED_NAME.fullmatch(value):
        return {"": "疑似姓名栏"}
    return {}


def _union(a,b):
    x,y,w,h = a
    u,v,s,t = b
    l,r = min(x,u),max(x+w,u+s)
    top,bottom = min(y,v),max(y+h,v+t)
    return [l,top,r-l,bottom-top]


def _neighbors(lines):
    """Two adjacent boxes may split an ID, email, name, or label from its value."""
    for i,(text,score,a) in enumerate(lines):
        x,y,w,h = a
        for j,(other,confidence,b) in enumerate(lines):
            if i == j:
                continue
            u,v,s,t = b
            same_row = (abs(y+h/2-v-t/2) <= .44*max(h,t)
                        and -.35*min(w,s) <= u-x-w <= 1.5*max(h,t))
            next_row = (_LABEL.fullmatch(_plain(text)) and -.2*h <= v-y-h <= 1.4*h
                        and x <= u+s and u <= x+w)
            if same_row or next_row:
                yield i,j,(text+other,min(score,confidence),_union(a,b))


def _hits(lines, terms):
    singles = [_match(line[0],terms) for line in lines]
    for (_,score,box), findings in zip(lines,singles):
        for pid, reason in findings.items():
            yield pid, reason, score, box
    for i,j,(text,score,box) in _neighbors(lines):
        for pid, reason in _match(text,terms).items():
            if pid not in singles[i] and pid not in singles[j]:
                yield pid, reason, score, box


def _distance(a,b):
    x,y,w,h = a
    u,v,s,t = b
    return max(abs(x+w/2-u-s/2)/max(w,s,.07),abs(y+h/2-v-t/2)/max(h,t,.07))


class _Report:
    def __init__(self, keywords, stride, fps):
        self.terms = {pid:set(filter(None,map(_key,words)))
                      for pid,words in keywords.items()}
        self.stride = stride
        self.fps = fps
        self.previous = -1
        self.active = []
        self.items = []

    def add(self, number, lines):
        # Use neighboring samples as conservative bounds, allowing one missed
        # interval to rejoin a moving line without bridging distant captions.
        for event in self.active:
            if event["_last"] == self.previous:
                event["end"] = number / self.fps
        self.active = [e for e in self.active if number - e["_last"] <= 2*self.stride]
        for pid, reason, score, box in _hits(lines,self.terms):
            choices = [e for e in self.active if e["pid"]==pid and e["reason"]==reason
                       and e["_last"]!=number and _distance(e["_box"],box)<.8]
            event = min(choices,key=lambda e: _distance(e["_box"],box),default=None)
            if event is None:
                event = dict(pid=pid,start=(self.previous+1)/self.fps,reason=reason,
                             score=0.,box=box,_margin=(0.,0.))
                self.active.append(event)
                self.items.append(event)
            else:
                # A moving badge may still be travelling after the last sampled
                # hit. Allow up to one more observed step on either end.
                prior = event["_box"]
                event["_margin"] = tuple(min(.08, max(m, abs(box[i]-prior[i]),
                    abs(box[i]+box[i+2]-prior[i]-prior[i+2])))
                    for i,m in enumerate(event["_margin"]))
            event["box"] = _union(event["box"],box)
            event.update(_box=box,_last=number,end=(number+1)/self.fps)
            if score>event["score"]:
                event.update(score=score,at=(number+.5)/self.fps,reliable=score>=.8)
        self.previous = number

    def finish(self):
        for e in self.items:
            e.pop("_last")
            e.pop("_box")
            for k in ("start","end","at","score"):
                e[k] = round(e[k],6)
            dx,dy = e.pop("_margin")
            x,y,w,h = e["box"]
            x0,x1 = round(max(0.,x-dx),6),round(min(1.,x+w+dx),6)
            y0,y1 = round(max(0.,y-dy),6),round(min(1.,y+h+dy),6)
            e["box"] = [x0,y0,round(x1-x0,6),round(y1-y0,6)]
        return self.items


def _edges(gray):
    return cv2.convertScaleAbs(cv2.Laplacian(gray,cv2.CV_16S))


def _samples(cap, stride):
    """Keep the strongest text-like edge onset between scheduled samples."""
    candidate, best, prev_gray, prev_edge = None, 0, None, None
    index = 0
    while True:
        ok,frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(cv2.resize(frame,(384,216),interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        edge = _edges(gray)
        if index % stride == 0:
            if candidate is not None:
                yield candidate
            candidate, best = None, 0
            yield index,frame
        else:
            change = cv2.absdiff(gray,prev_gray) > 29
            score = np.count_nonzero(change & (cv2.subtract(edge,prev_edge) > 48))
            if score >= 35 and score > best:
                candidate, best = (index,frame), score
        prev_edge, prev_gray, last = edge, gray, frame
        index += 1
    if candidate is not None:
        yield candidate
    if index and (index-1)%stride and (candidate is None or candidate[0] != index-1):
        yield index-1,last


def scan(video: Path, keywords: dict[str,list[str]], progress) -> dict:
    """Sample the rendered MP4. Empty pid denotes a project-wide or generic rule."""
    path = engine._local(video)
    cap = cv2.VideoCapture(str(path),cv2.CAP_FFMPEG)
    warnings = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not 1 <= fps <= 120 or count<1:
            raise ValueError("无法读取成片文字画面")
        stride = max(1, round(fps/_SAMPLE_FPS))
        report = _Report(keywords, stride, fps)
        progress(0.,"加载离线文字模型")
        reader = _Reader()
        checked = 0
        for number,frame in _samples(cap,stride):
            report.add(number,reader.read(frame))
            checked += 1
            progress(min(.99,(number+1)/count),f"检查字幕与工牌 · 已抽查 {checked} 帧")
        if not checked or report.previous+1!=count:
            raise ValueError("成片文字检测未能读完全部画面")
        if reader.limited:
            warnings.append("部分画面文字过密，单帧仅识别面积较大的 64 处，请人工检查。")
    finally:
        cap.release()
    progress(1.,"文字检查完成")
    return dict(events=report.finish(),checked=checked,sample_fps=round(fps/stride,3),
                warnings=warnings)
