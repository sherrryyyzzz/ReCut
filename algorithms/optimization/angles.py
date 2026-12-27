"""Measure usable picture and choose contiguous edits among already safe candidates."""
from __future__ import annotations

from collections import Counter
import cv2
import numpy as np

from algorithms.optimization.continuity import transition_score
from algorithms.optimization.reactions import MouthActivity, bonus


class CameraView:
    """Bounded streaming statistics, no pixels or identity descriptors kept on disk."""
    def __init__(self):
        self.next = -1.
        self.samples = 0
        self.exposed = self.detail = self.faces = self.motion = 0.
        self.pairs = self.cuts = 0
        self.previous = None
        self.max_group = 0
        self.mouth = MouthActivity()

    def add(self, frame, now, faces, internal_cut):
        if internal_cut:
            self.cuts += 1
            self.previous = None
        self.mouth.add(frame, now, faces, internal_cut)
        self.max_group = max(self.max_group, len(faces))
        if now+1e-6 < self.next:
            return
        self.next = now+.16
        gray = cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA),
                            cv2.COLOR_BGR2GRAY)
        mean, std = cv2.meanStdDev(gray)
        contrast = min(float(std[0, 0])/26., 1.)
        self.exposed += contrast * min(1., float(mean[0, 0])/40., (255.-float(mean[0, 0]))/40.)
        # Reward useful edges up to a ceiling so texture/noise cannot win on its own.
        edges = cv2.Laplacian(gray, cv2.CV_16S)
        self.detail += min(1., cv2.mean(cv2.convertScaleAbs(edges))[0]/12.)
        self.faces += min(1., max((box[3] for box in faces.values()), default=0.)/.22)
        if self.previous is not None:
            diff = cv2.absdiff(gray, self.previous)
            # Only large, frame-wide changes count. A speaking face can move normally.
            self.motion += max(0., min(1., (float((diff > 29).mean())-.15)/.45))
            self.pairs += 1
        self.previous = gray
        self.samples += 1

    def result(self):
        n = max(1,self.samples)
        exposure, detail = self.exposed/n, self.detail/n
        stability = 1.-self.motion/max(1,self.pairs)
        return dict(usable=round(100*exposure*(.50+.30*detail+.20*stability)),
                    detail=round(100*detail), stability=round(100*stability),
                    face=round(100*self.faces/n), cuts=self.cuts, simultaneous=self.max_group,
                    mouth=self.mouth.result())


def picture_score(base, main, candidate):
    """Retain legacy ordering on old projects. Scores are heuristics, not probabilities."""
    view = candidate.get("view")
    if not view:
        return base
    quality = view["usable"]
    if main.get("view",{}).get("face",0) >= 40:
        # A cutaway without a face can still be valuable. Use only a modest preference.
        quality = .82*quality + .18*view["face"]
    value = .66*base + .34*quality - min(16, 6*view["cuts"])
    if candidate.get("paired")==main.get("id") and candidate.get("auto_event")==main.get("event"):
        value += .05*(candidate.get("sync",{}).get("score",70)-70)
    return round(min(100.,max(0.,value+bonus(main,candidate))))


def bridge(left,right,crops):
    """Adjacent decisions are evaluated against their real neighbours, including pins."""
    a,b = left["id"],right["id"]
    similarity = transition_score(left,right,crops.get(a),crops.get(b))
    value = .17*((similarity if similarity is not None else 70)-70)
    if (left.get("video") and left.get("video")==right.get("video") and
            abs(left["end"]-right["start"])<.003 and a not in crops and b not in crops):
        if similarity is not None and similarity>=92:
            # Unbroken camera take without another jump at this edge.
            value += 3.0
    elif min(left["end"]-left["start"],right["end"]-right["start"]) < 1.15:
        value -= 4.
    return value


def refine_sequence(main,records,chosen,scores,crops,overrides):
    """Viterbi over unique, synchronized event slots. Shared pools keep their assignment.

    A free slot can never compete with another row for a candidate. Previously pinned
    decisions and the one-to-one solution for repeated event tags are fixed states.
    """
    counts=Counter(s.event for s in main.values())
    states=[]
    tuned=set()
    for sid,s in main.items():
        use=chosen.get(sid)
        if not use:
            continue
        pool=scores.get(sid,{})
        free=(sid not in overrides and counts[s.event]==1 and len(pool)>1 and
              all(records[c].get("paired")==sid and records[c].get("view") and
                  records[c].get("auto_event")==s.event for c in pool))
        if free:
            tuned.add(sid)
        states.append((sid,list(pool) if free else [use]))
    if not tuned:
        return tuned
    # A camera may also be present in the main edit. A near-identical join
    # between two different files can continue the same long reaction shot.
    # Retain elapsed time as a Viterbi state so a series of locally smooth
    # cuts cannot silently become a long hold on one listener.
    rhythm = any(records[c].get("reaction") for _,cols in states for c in cols)
    back=[]
    prev={}
    for sid,choices in states:
        local,parents={},{}
        for c in choices:
            points=scores[sid][c] if sid in tuned else 0
            clip=records[c]
            length=round((clip["end"]-clip["start"])*100) if rhythm else 0
            if not prev:
                local[c,min(length,1150)]=points
                continue
            edges={}
            for key,prior in prev.items():
                p,elapsed=key
                if p not in edges:
                    edge=bridge(records[p],clip,crops)
                    close=False
                    if rhythm and p not in crops and c not in crops:
                        similarity=transition_score(records[p],clip)
                        close=similarity is not None and similarity>=94
                    edges[p]=(edge,close)
                edge,close=edges[p]
                total=elapsed+length if close else length
                # No hard cut quota. Another safe angle must still score well.
                cost=.018*max(0,total-1150) if close else 0.
                value=prior+points+edge-cost
                state=(c,min(total,1150))
                if state not in local or value>local[state]:
                    local[state]=value
                    parents[state]=key
        back.append(parents)
        prev=local
    last=max(prev,key=prev.get)
    for (sid,_),parents in zip(reversed(states),reversed(back)):
        if sid in tuned:
            chosen[sid]=last[0]
        last=parents.get(last)
    return tuned
