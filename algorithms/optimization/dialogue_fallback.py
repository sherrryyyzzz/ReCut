"""Recover speech across a lost mouth track using local evidence only."""
from collections import defaultdict
from math import hypot
from statistics import median

import numpy as np


def _families(similarity, indices):
    """Group windows sharing many of the same acoustic neighbours.

    Do not merge through chains of single links (especially at a handoff).
    """
    matrix = similarity[np.ix_(indices,indices)]
    edges = np.clip((matrix-.35)/.25,0.,1.)
    edges /= np.maximum(.001,np.linalg.norm(edges,axis=1,keepdims=True))
    common = edges @ edges.T > .46
    remaining = np.ones(len(indices),bool)
    while remaining.sum() >= 5:
        counts = common[:,remaining].sum(axis=1)*remaining
        k = int(counts.argmax())
        if counts[k] < 5:
            break
        part = common[k] & remaining
        yield indices[part]
        remaining[part] = False


def motion(raw):
    """Measure motion of a single tracked head, without locating missing lips."""
    signals = {}
    for s in raw:
        tracks = s.get("tracks",{})
        if (not tracks or s.get("exclude") or s.get("distant_group")
                or (s.get("view") or {}).get("simultaneous")!=1):
            continue
        key, track = max(tracks.items(),key=lambda kv:len(kv[1]))
        if (len(track)<.85*sum(map(len,tracks.values())) or
                len(s.get("observed",{}).get(key,())) < 8):
            continue
        bins = defaultdict(list)
        for t,x,y,w,h in track:
            if w>=.09 and h>=.16 and 0<=t<s["end"]-s["start"]:
                bins[int((t+1.e-6)/.8)].append((t,x+w/2,y+h/2,h,y+h>=.985))
        result = {}
        for k,rows in bins.items():
            steps = [hypot(u-x,v-y)/((a+b)/2)
                     for (t,x,y,a,_),(r,u,v,b,_) in zip(rows,rows[1:])
                     if .02<=r-t<=.25 and .72<a/b<1.4]
            if len(steps)>=3:
                result[k] = (sum(min(d,.07) for d in steps)/len(steps),
                             sum(p[-1] for p in rows)*2 >= len(rows))
        if result:
            signals[s["id"]] = result
    return signals


def _map_missing(families, evidence, movement):
    """Only admit distinctive motion for a persistently cropped portrait.

    An active listener can mimic the speaker. Require a full acoustic group
    with repeated motion, a personal baseline and a clear winning match.
    One person cannot absorb several different unmatched groups.
    """
    series = defaultdict(dict)
    for k, data in movement.items():
        for camera, observation in data.items():
            series[camera][k] = observation
    candidates = {}
    for camera,rows in series.items():
        if (len(rows)<24 or sum(cropped for speed,cropped in rows.values())<.65*len(rows)
                or sum(e.get(camera,0.)>.20 for e in evidence.values())>=.10*len(rows)):
            continue
        if median(speed for speed,_ in rows.values())>.001:
            candidates[camera] = rows
    if not candidates:
        return {}
    possible = []
    for idx, keys in enumerate(families):
        if len(keys)<8 or max(sum(evidence[k].get(c,0.) for k in keys)/len(keys)
                              for c in set().union(*(evidence[k] for k in keys)))>.24:
            continue
        group = set(keys)
        for camera,rows in candidates.items():
            values = [rows[k][0] for k in keys if k in rows]
            outside = [speed for k,(speed,_) in rows.items() if k not in group]
            if len(values)<.8*len(keys) or len(outside)<16:
                continue
            ratio = median(values)/max(.001,median(outside))
            if ratio>=1.28 and median(values)>.005:
                possible.append((ratio,idx,camera))
    result = {}
    used = set()
    for strength,idx,cam in sorted(possible, reverse=True):
        if idx in result or cam in used:
            continue
        others = [v for v,i,c in possible if i==idx and c!=cam and c not in used]
        if others and strength<1.25*max(others):
            continue
        # Another voice with stronger competing evidence prevents an assignment.
        if any(c==cam and i!=idx and i not in result and v>=strength*.90
               for v,i,c in possible):
            continue
        result[idx]=cam
        used.add(cam)
    return result


def _short_returns(similarity, evidence, movement, families):
    """A brief hidden reply needs a second, independently visible utterance.

    Require a tight pair of voice windows plus a distant direct acoustic
    match where the same unusually active head shows lip movement. Never
    use an inferred identity as a new anchor or allow a chain of transfers.
    """
    if len(evidence)<24 or not movement:
        return {}
    busy = {k for keys in families if len(keys)>=8 for k in keys}
    free = sorted(k for k in evidence if k not in busy)
    speeds = defaultdict(dict)
    for k, row in movement.items():
        for cam,(speed,_) in row.items():
            speeds[cam][k] = speed
    candidates = {}
    for cam, trace in speeds.items():
        if len(trace)<24 or sum(evidence[k].get(cam,0.)>=.2 for k in trace)>.22*len(trace):
            continue
        threshold = max(.012,2.*median(trace.values()))
        vigorous = {k for k,v in trace.items() if v>threshold}
        if len(vigorous)<3:
            continue
        for k in free:
            if k+1 not in free or similarity[k,k+1]<.62:
                continue
            core = {k,k+1}
            for j in (k-1,k+2):
                if j in free and min(similarity[j,k],similarity[j,k+1])>.48:
                    core.add(j)
            if len(core)<3 or len(core & vigorous)<2 or not core<=trace.keys():
                continue
            if max(sum(evidence[i].get(c,0.)>.55 for i in core) for c in speeds)>=2:
                continue
            # An isolated voice with no independently observed mouth stays unknown.
            remote=[j for j in free if abs(j-k)>5 and j in vigorous
                    and evidence[j].get(cam,0.)>=.32
                    and min(similarity[j,k],similarity[j,k+1])>.35
                    and max(similarity[j,k],similarity[j,k+1])>.44]
            if not remote or any(min(similarity[j,k],similarity[j,k+1])>.48 for j in busy):
                continue
            for j in core.union(remote):
                candidates.setdefault(j,set()).add(cam)
    return {k:next(iter(cams)) for k,cams in candidates.items() if len(cams)==1}


def recover(samples, lips, similarity, votes, tracks):
    if similarity is None or len(lips)<20:
        return votes
    rows = defaultdict(list)
    movement = defaultdict(dict)
    for (row,pool,a,b,*_), (t,activity) in zip(samples,lips):
        k = int(t/.8)
        if k<0 or k>=len(similarity) or similarity[k,k]<.9:
            continue
        rows[k].append(activity)
        if tracks:
            for camera,(sid,_) in [*pool.items(),("",(row["id"],0))]:
                observed = tracks.get(sid,{}).get(int((a+b)/1.6))
                if observed:
                    movement[k][camera]=observed
    if len(rows)<10:
        return votes
    evidence = {k:{c:sum(r.get(c,0.) for r in group)/len(group)
                   for c in set().union(*group)} for k,group in rows.items()}
    families = list(_families(similarity,np.array(sorted(rows))))
    missing = _map_missing(families,evidence,movement)
    result = votes.copy()
    for i,keys in enumerate(families):
        cam = missing.get(i)
        if cam is not None:
            for k in keys:
                if cam in movement[k]:
                    result[int(k)]=cam
            continue
        # For intermittent loss, require independent, unambiguous lip anchors
        # from the same voice. Never feed a recovered label back as evidence.
        anchors = defaultdict(list)
        for k in keys:
            ordered = sorted(((v,c) for c,v in evidence[k].items()),reverse=True)
            if len(ordered)<2:
                continue
            (v,c),(other,_) = ordered[:2]
            if v>=.36 and v-other>=.16 and votes.get(k)==c:
                anchors[c].append(k)
        if not anchors:
            continue
        winner = max(anchors,key=lambda c:len(anchors[c]))
        support = anchors[winner]
        if len(support)<3 or len(support)<3*sum(len(v) for c,v in anchors.items() if c!=winner):
            continue
        for k in keys:
            if (votes.get(k) is not None or max(evidence[k].values(),default=0.)>=.18
                    or not all(winner in r for r in rows[k])):
                continue
            if sum(abs(k-j)>1 and similarity[k,j]>.45 for j in support)>=2:
                result[int(k)]=winner
    result.update(_short_returns(similarity,evidence,movement,families))
    return result
