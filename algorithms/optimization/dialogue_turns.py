"""Associate mouth motion within a local voice turn, without enrolling speakers."""
from functools import lru_cache
from pathlib import Path
import subprocess
from threading import Lock

import numpy as np

from ..detection.mask_links import _local

_LOCK = Lock()


@lru_cache(maxsize=4)
def _similarity(file, duration, voice):
    """Only cache local similarities. PCM and voice vectors are temporary."""
    from ..detection.speaker import _Models, _audio, _ROOT, _SPEAKER
    if not (_ROOT/_SPEAKER).is_file():
        return None
    with _audio(file[0],duration=duration) as proc:
        try:
            raw, _ = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return None
    pcm = np.frombuffer(raw,dtype="<f4")
    if proc.returncode or len(pcm)<max(25600,(duration-.06)*16000) or not np.isfinite(pcm).all():
        return None
    model = _Models()
    centers, samples = [], []
    count = (len(voice)+39)//40
    for k in range(count):
        if sum(voice[k*40:k*40+40]) < 15:
            continue
        start = min(len(pcm)-25600,max(0,k*12800-6400))
        samples.append(model.embed(pcm[start:start+25600]))
        centers.append(k)
    if not samples:
        return None
    matrix = np.stack(samples)
    similarity = np.zeros((count,count),np.float32)
    similarity[np.ix_(centers,centers)] = matrix @ matrix.T
    return similarity


def affinities(doc, folder, voice):
    mains = [v for v in doc["videos"] if v["role"]=="main"]
    if len(mains)!=1 or not 500<=len(voice)<=15000:
        return
    video = mains[0]
    path = _local(Path(folder).resolve(),video.get("proxy"),r"proxy/[A-Za-z0-9_-]+\.mp4")
    if path:
        try:
            with _LOCK:
                return _similarity(path,video["duration"],voice)
        except (ValueError, OSError, ImportError, RuntimeError, OverflowError):
            return


def infer(samples, similarity):
    """Use corroborating lips from nearby, acoustically similar speech.

    Each sample is one observed time with scores per camera. An ambiguous
    or unsupported match stays unknown. Never promote an inaudible window.
    """
    if similarity is None:
        return {}
    bins = {}
    for t, evidence in samples:
        k = int(t/.8)
        if k < len(similarity) and similarity[k,k] > .9:
            bins.setdefault(k, []).append(evidence)
    strengths = {}
    for k, series in bins.items():
        cams = set().union(*(s.keys() for s in series))
        strengths[k] = {c:sum(s.get(c,0.) for s in series)/len(series) for c in cams}
    votes = {}
    for k, local in strengths.items():
        weights = {j:min(1., max(0., float(similarity[k,j])-.30)/.22)
                   for j in range(max(0,k-10),k+11) if j in strengths}
        total = sum(weights.values())
        if total < 1.7 or len(local)<2:
            continue
        ranked = sorted([(sum(w*strengths[j].get(c,0.) for j,w in weights.items())/total,c)
                         for c in local],reverse=True)
        first,second = ranked[:2]
        if first[0]>=.115 and first[0]-second[0]>=.075 and first[0] >= second[0]*1.5:
            votes[k] = first[1]
    return votes
