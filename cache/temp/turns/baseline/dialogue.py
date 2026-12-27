"""Select synchronized portraits during long, automatically replaced conversations.

A parent shot stays the unit of approval and manual correction. A smaller
picture edit can use only an already admitted take within exactly that event.
"""
from collections import Counter, defaultdict

from . import dialogue_signal, dialogue_turns, speech_cuts
from .mosaic import targets


def _pool(row, index, settings, counts):
    origin = index[row["id"]]
    event = origin.get("event")
    blocked = set(settings["blocked"])
    edits = settings.get("edits", {})
    if (row["action"] != "replace" or row.get("crop") or row.get("lead_in")
            or not event or counts[event] != 1 or event != origin.get("auto_event")
            or row["id"] in settings.get("overrides", {}) or row["id"] in edits
            or origin.get("mute") or origin.get("exclude") or origin.get("view", {}).get("cuts")
            or not 1.6 <= origin["end"]-origin["start"] <= 15):
        return {}
    candidates = {}
    for item in row.get("candidates", ()):
        s = index[item["id"]]
        sync = s.get("sync") or {}
        view = s.get("view") or {}
        lag = sync.get("offset")
        if (item.get("mosaic") or s["role"] != "alt" or s["id"] in edits or targets(s, blocked)
                or any(s.get(k) for k in ("exclude","mute","hold","guard","distant_group","foreground_margin"))
                or view.get("simultaneous") != 1 or view.get("cuts") != 0 or view.get("face", 0) < 30
                or s.get("event") != event or s.get("auto_event") != event or s.get("paired") != row["id"]
                or sync.get("method") not in ("audio","both") or (sync.get("score") or 0) < 70
                or not isinstance(lag,(float,int)) or abs(s["start"]-origin["start"]-lag) > .041
                or abs((s["end"]-s["start"])-(origin["end"]-origin["start"])) > .0001):
            continue
        candidates[s["video"]] = (s["id"], item["score"])
    if row["use"] not in (v[0] for v in candidates.values()):
        return {}
    return candidates


def _cue(signals, sid, t):
    for window in signals.get(sid, {}).get("windows", ()):
        if window["start"] <= t < window["end"]:
            confidence = window["confidence"]
            return (window["speech"]*confidence, window["reaction"]*confidence, confidence)
    return (0.,0.,0.)


def _samples(group, signals):
    for row, shot, pool in group:
        length = round(shot["end"]-shot["start"],6)
        # 400 ms = 10 source frames at 25 fps and 12 output frames at 30 fps.
        bounds = [round(i*.4, 6) for i in range(max(1,round(length/.4)))] + [length]
        for a,b in zip(bounds,bounds[1:]):
            at = (a+b)/2
            evidence = {cam:_cue(signals, sid, at) for cam,(sid,_) in pool.items()}
            main = _cue(signals, shot["id"], at)
            t = round(shot["start"]+a,6)
            yield row, pool, a, b, t, evidence, main


def _beats(group, signals, voice, similarity=None):
    beats = []
    samples = list(_samples(group,signals))
    lips = [(t+(b-a)/2, {**{cam:v[0] for cam,v in evidence.items()}, "":main[0]})
            for _,_,a,b,t,evidence,main in samples]
    speakers = dialogue_turns.infer(lips,similarity)
    for (row,pool,a,b,t,evidence,main),(center,activity) in zip(samples,lips):
        first, second = sorted(((v,c) for c,v in activity.items()),reverse=True)[:2]
        # Ambiguous lip motion may be overlapping speech, chewing or a smile.
        talker = speakers.get(int(center/.8))
        if talker is None and first[0] >= .36 and first[0]-second[0] >= .10:
            talker = first[1]
        quality = max(score for sid,score in pool.values())
        scores = {}
        for cam, (sid,score) in pool.items():
            talking, reaction, conf = evidence[cam]
            value = min(0., (score-quality)*.021) + .26*conf
            if conf < .25:
                value -= 1.
            if talker == cam:
                value += 1.35 + 1.85*talking
            elif talker is None:
                value += 1.25*talking + 3.*reaction
            else:
                value += 4.6*min(.8,reaction) - .28*talking
            scores[cam] = value
        beats.append((row, pool, a, b, scores, talker, speech_cuts._voiced(voice,t)))
    return beats


def _choose(beats):
    """Optimize the whole run, keeping a continuous take's age across slot boundaries."""
    prev, history = {}, []
    for i, (_, pool, a, b, scores, speaker, voiced) in enumerate(beats):
        duration = b-a
        frames = round(30*duration)
        curr, link = {}, {}
        for cam in pool:
            if not prev:
                curr[cam,frames] = scores[cam]*duration
                continue
            for key, total in prev.items():
                last, age = key
                if cam == last:
                    elapsed = age+frames
                    # A still listener becomes stale much faster than an active speaker.
                    grace = 9.5 if speaker == cam else 5.2
                    penalty = duration*(max(0., elapsed/30-grace)*.45 +
                                        max(0., elapsed/30-11.6)*2.8)
                else:
                    elapsed = frames
                    handoff = speaker == cam and beats[i-1][5] != speaker
                    penalty = 1.12 + .9*voiced - (1.15 if handoff else 0.)
                    # Leave room to read the reaction, including its recovery.
                    if age < 72:
                        penalty += 9.*(72-age)/30
                v = total+duration*scores[cam]-penalty
                candidate = (cam,min(450,elapsed))
                if v > curr.get(candidate, float("-inf")):
                    curr[candidate], link[candidate] = v,key
        prev = curr
        history.append(link)
    # Prefer to end on the speaker if the last words are still in progress.
    final = beats[-1][5]
    key = max(prev,key=lambda k:prev[k]-max(0,72-k[1])*.25
              -(4. if final in beats[-1][1] and k[0]!=final else 0.))
    chosen = []
    for link in reversed(history):
        chosen.append(key[0])
        key = link.get(key)
    return chosen[::-1]


def _apply(group, signals, voice, similarity=None):
    if sum(s["end"]-s["start"] for _,s,_ in group)<10:
        return
    beats = _beats(group,signals,voice,similarity)
    if not any(talker is not None for *_,talker,_ in beats):
        return
    cuts = defaultdict(list)
    for (row,pool,a,b,_,speaker,_),cam in zip(beats, _choose(beats)):
        selection = cuts[row["id"]]
        sid = pool[cam][0]
        if selection and selection[-1]["use"] == sid:
            selection[-1]["end"] = b
        else:
            selection.append(dict(use=sid,start=a,end=b))
    for row,shot,pool in group:
        parts = cuts[row["id"]]
        if len(parts)==1 and parts[0]["use"] == row["use"]:
            continue
        row["use"] = parts[0]["use"]
        if len(parts)>1:
            row["angles"] = parts
        row["reason"] = "根据同期口型、听众反应和连续近景时长选择机位。" + (
            f"本段采用 {len(parts)} 个同期画面。" if len(parts)>1 else "")


def direct(doc, shots, plan, folder):
    """Only process long runs of multiple safe, automatically synced close-ups."""
    state = doc["settings"]
    if len(state.get("blocked",())) != 1 or state.get("mosaic"):
        return
    index = {s["id"]:s for s in shots}
    counts = Counter(index[r["id"]].get("event") for r in plan)
    groups, group = [], []
    for row in plan:
        s = index[row["id"]]
        pool = _pool(row,index,state,counts)
        if group and (len(pool)<2 or s["video"] != group[-1][1]["video"]
                      or abs(s["start"]-group[-1][1]["end"]) > .001):
            groups.append(group)
            group = []
        if len(pool)>=2:
            group.append((row,s,pool))
    if group:
        groups.append(group)
    groups = [g for g in groups if sum(s["end"]-s["start"] for _,s,_ in g)>=10]
    if not groups:
        return
    voice = speech_cuts._voice_track(doc,folder.resolve())
    if not voice:
        return
    signals = dialogue_signal.extract(doc, shots, folder)
    if not signals:
        return
    similarity = dialogue_turns.affinities(doc,folder,voice)
    for group in groups:
        _apply(group,signals,voice,similarity)


def expand(plan):
    """Flatten within-event picture decisions on the same clock for rendering and audit."""
    for row in plan:
        if not row.get("angles"):
            yield row
            continue
        if row["action"]!="replace" or row.get("crop") or row.get("lead_in"):
            raise ValueError("同期画面不能与其他处理叠加")
        available = {c["id"] for c in row["candidates"] if not c.get("mosaic")}
        end = 0.
        for part in row["angles"]:
            if part["use"] not in available or part["start"]!=end or not part["end"]>end:
                raise ValueError("同期片段有空隙、重叠或不在候选中")
            end = part["end"]
            yield dict(row, use=part["use"], piece=part)
