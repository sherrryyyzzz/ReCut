"""Look for short, uncommon voices without relaxing any camera restrictions."""
from collections import Counter, defaultdict

import numpy as np


def resolve(samples, similarity, votes):
    """Revisit strongly connected speech pairs when mouth evidence is weak.

    In a short answer, the visible approach and release may be more informative
    than the middle. Require a unique infrequent voice candidate and a distinct
    acoustic neighbourhood. Neither a rare camera nor silence is sufficient.
    """
    if similarity is None or len(samples) < 24:
        return votes
    seen = defaultdict(list)
    for t,lip in samples:
        k = int(t/.8)
        if 0 <= k < len(similarity) and similarity[k,k] > .9:
            seen[k].append(lip)
    if len(seen) < 12:
        return votes
    result = votes.copy()
    cams = sorted({c for frames in seen.values() for f in frames for c in f})
    if len(cams) < 2:
        return votes
    scores = {k:np.mean([[lip.get(c,0.) for c in cams] for lip in frames],axis=0)
              for k,frames in seen.items()}
    tally = Counter(votes.get(k) for k in seen)
    for k in seen:
        if k+1 not in seen or similarity[k,k+1] < .64:
            continue
        if np.maximum(scores[k],scores[k+1]).max() > .16:
            continue
        far = [j for j in seen if j<k-2 or j>k+3]
        if not far:
            continue
        remote = similarity[k:k+2,far].mean(axis=0)
        if remote.max() > .54:
            continue
        edge = [j for j in (k-1,k+2,k+3) if j in seen]
        if len(edge) < 2:
            continue
        support = []
        for i,cam in enumerate(cams):
            if tally[cam] > .15*len(seen) or not all(cam in s for s in seen[k]+seen[k+1]):
                continue
            onset = max(scores[j][i]*(.55 if j==k+3 else 1.) for j in edge)
            if onset < .17:
                continue
            if (cam not in [votes.get(j) for j in edge]
                    and min(scores[j][i] for j in edge[:2]) < .08):
                continue
            support.append(cam)
        if len(support) != 1:
            continue
        winner = support[0]
        result[k] = result[k+1] = winner
        for j in (k-1,k+2):
            if j in seen and similarity[k:k+2,j].mean() > .54:
                result[j] = winner
        # A reply may come back after another person speaks, including when
        # that camera is unavailable. A voice label does not grant picture use.
        for j,link in zip(far,remote):
            if link < .44:
                continue
            peers = [v for v in seen if abs(v-j)>2]
            if max(peers,key=lambda v:similarity[j,v]) in (k,k+1):
                result[j] = winner
    return result


def exchanges(beats):
    """Give successive short replies extra weight on the 400 ms picture grid."""
    runs = []
    start = 0
    for i in range(1,len(beats)+1):
        if i < len(beats) and beats[i][5] == beats[start][5]:
            continue
        speaker = beats[start][5]
        if speaker is not None:
            runs.append((start,i,speaker))
        start = i
    for n,(lo,hi,speaker) in enumerate(runs):
        if not 2 <= hi-lo <= 6:
            continue
        if not any(c != speaker and b-a <= 7 and (0 <= a-hi <= 4 or 0 <= lo-b <= 4)
                   for a,b,c in runs[max(0,n-2):n+3]):
            continue
        for i in range(lo,hi):
            if speaker in beats[i][1]:
                beats[i][4][speaker] += 1.2
    return beats
