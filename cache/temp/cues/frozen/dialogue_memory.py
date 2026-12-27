"""Pool repeated speech from one contiguous group of synchronized portraits."""
from collections import defaultdict

import numpy as np


def _unrelated_motion(graph, cues, indices):
    """Reject transfer from a face that moves equally often on unrelated voices.

    Contrast non-adjacent, directly linked speech with a background of other
    voices. Do not turn a missing track or short conversation into a veto.
    """
    distance = np.abs(np.subtract.outer(indices, indices))
    near = (graph > .12) & (distance > 1)
    far = (graph < .025) & (distance > 2)
    n, m = near.sum(axis=1, keepdims=True), far.sum(axis=1, keepdims=True)
    associated = (near @ cues) / np.maximum(1,n)
    unrelated = (far @ cues) / np.maximum(1,m)
    return ((n >= 6) & (m >= 10) & (unrelated >= .10)
            & (associated < unrelated + .055) & (associated < .43))


def recover(samples, similarity, local):
    """Extend local attribution with corroborating voice and mouth observations.

    Keep the anonymous main track in the vote, even if it may never be shown.
    Labels only describe voices. The picture scheduler retains its own allowlist.
    """
    if similarity is None:
        return local
    series = defaultdict(list)
    for center, activity in samples:
        k = int(center/.8)
        if 0 <= k < len(similarity) and similarity[k,k] > .9:
            series[k].append(activity)
    indices = sorted(series)
    cams = sorted({cam for rows in series.values() for row in rows for cam in row})
    if len(indices) < 8 or len(cams) < 2:
        return local
    lips = np.array([[np.mean([row.get(cam,0.) for row in series[k]])
                      for cam in cams] for k in indices])
    # Avoid a positive feedback loop from the same or adjacent windows.
    graph = similarity[np.ix_(indices,indices)].astype(float)
    np.fill_diagonal(graph,0.)
    graph = np.clip(graph-.33,0.,.36)
    graph[np.abs(np.subtract.outer(indices,indices)) < 2] *= .22
    weights = graph / np.maximum(.001, graph.sum(axis=1,keepdims=True))
    cues = np.maximum(0.,lips-.06)
    unreliable = _unrelated_motion(graph,cues,indices)
    # A constantly moving face should not own every voice in the room.
    baseline = np.maximum(.05,cues.mean(axis=0))
    direct = weights @ cues
    indirect = weights @ direct
    votes = local.copy()
    for n,k in enumerate(indices):
        peers = np.flatnonzero(graph[n] > .085)
        if (len(peers) < 2 or indices[peers[-1]]-indices[peers[0]] < 2
                or graph[n].max() < .145):
            continue
        support = (direct[n] + .7*indirect[n] + .30*cues[n]) / (.08+baseline)**.6
        first,second = np.argsort(support)[-2:][::-1]
        # A distinct movement here can still corroborate the remote vote.
        if unreliable[n,first] and cues[n,first] < max(.23,baseline[first]+.10):
            continue
        if (all(cams[first] in row for row in series[k])
                and support[first] > .38 and support[first] > 1.22*support[second]
                and (direct[n,first] > .05 or indirect[n,first] > .09)):
            votes[k] = cams[first]
    # A brief pause may have no embedding. If one exists, do not bridge
    # over a voice that differs from both neighbours.
    available = defaultdict(list)
    for center,activity in samples:
        available[int(center/.8)].append(activity)
    for k in range(indices[0]+1,indices[-1]):
        if (k in available and k not in votes and k-1 in votes and votes[k-1] == votes.get(k+1)
                and similarity[k-1,k+1] > .40
                and (k not in series or max(similarity[k,k-1],similarity[k,k+1]) > .15)
                and all(votes[k-1] in row for row in available[k])):
            votes[k] = votes[k-1]
    return votes
