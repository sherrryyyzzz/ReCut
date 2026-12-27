"""Balance complete reaction shots and speech turns on the common picture clock."""


from collections import Counter


def prepare(samples,beats):
    """Score the approach and recovery around a reaction as well as its peak."""
    movement, scores = [], []
    for (*_,evidence,_),beat in zip(samples,beats):
        speaker = beat[5]
        movement.append({cam: (min(.85,response) + .25*mouth if cam!=speaker else 0.)
                         for cam,(mouth,response,confidence) in evidence.items()})
    for i,beat in enumerate(beats):
        row,pool,a,b,prior,who,voice = beat
        values = {}
        for cam in pool:
            val = prior[cam]
            if who != cam:
                peak = max(movement[j].get(cam,0.)*weight
                           for delta,weight in ((-2,.40),(-1,.80),(0,1.),(1,.83),(2,.48))
                           if 0 <= (j:=i+delta) < len(movement))
                # A visible response is especially useful if that listener
                # picks up the conversation in the next few seconds.
                val += (6. if any(q[5]==cam for q in beats[i+1:i+9]) else 4.)*peak
                # Favour a sustained gesture over cutting to the same listener
                # just after the movement has stopped.
                if any(all(m.get(cam,0.) > .70 for m in movement[j:j+4])
                       for j in range(max(0,i-3),min(i+1,len(movement)-3))):
                    val += 1.2
            values[cam] = val
        scores.append((row,pool,a,b,values,who,voice,movement[i]))
    return scores


def bridge(beats, cuts):
    """Stay on the outgoing speaker for a short return, avoiding another cut."""
    starts = _boundaries(cuts)
    for lo,at,end in zip(starts,starts[1:],starts[2:]):
        cam = cuts[at-1]
        if cam not in [beat[5] for beat in beats[max(0,at-4):at]] or at-lo<12:
            continue
        for k in range(at,min(end-5,at+5)):
            if beats[k][5]!=cam:
                continue
            stop=k+1
            while stop<end and beats[stop][5]==cam:
                stop+=1
            if (stop-k<=4 and stop-lo<=30 and end-stop>=5 and
                    all(cam in beat[1] for beat in beats[at:stop])):
                cuts[at:stop]=[cam]*(stop-at)
            break
    return cuts


def anticipate(beats, cuts):
    """Keep a responding listener's gesture together with the following turn."""
    starts = _boundaries(cuts)
    for lo,at,end in zip(starts,starts[1:],starts[2:]):
        cam = cuts[at]
        if all(b[5]!=cam for b in beats[at:min(at+7,end)]):
            continue
        for i in range(max(lo+5,at-7),at):
            if beats[i][7].get(cam,0.) < .40:
                continue
            onset = max(i-2,lo+5)
            # An incoming speaker's preparatory movement should not erase
            # a more valuable, still unfolding response on the outgoing shot.
            outgoing = cuts[at-1]
            if any(getattr(x[7],"protected",None)==outgoing for x in beats[onset:at]):
                continue
            if end-onset <= 27 and all(cam in beat[1] for beat in beats[onset:at]):
                cuts[onset:at] = [cam]*(at-onset)
                break
    return cuts


def _boundaries(cuts):
    return [0]+[i for i in range(1,len(cuts)) if cuts[i]!=cuts[i-1]]+[len(cuts)]


class _Reply(dict):
    """Remember the speaker when anticipating a future listener cut."""
    def __init__(self, movement, camera):
        super().__init__(movement)
        self.protected = camera


class _Reply(dict):
    """Remember the speaker when anticipating a future listener cut."""
    def __init__(self, movement, camera):
        super().__init__(movement)
        self.protected = camera


def cue_replies(beats, voices, supported):
    """Give short replies the approach beat instead of chasing a moving listener.

    A voice bin covers two picture beats. Protect a confirmed answer through
    the later cut-anticipation pass. The standard duration, handoff and
    continuity costs still decide whether a cut can be made.
    """
    if len(beats) < 25:
        return
    counts = Counter(v for v in voices if v is not None)
    windows = sum(counts.values())
    if windows < 12:
        return
    edges = _boundaries(voices)
    turns = [(a, b, voices[a]) for a, b in zip(edges, edges[1:]) if voices[a] is not None]
    for n, (a, b, cam) in enumerate(turns):
        if not 2 <= b-a <= 6 or not all(cam in x[1] for x in beats[a:b]):
            continue
        confirmed = sum(supported[a:b]) >= 2
        if not confirmed:
            # For ordinary visual votes require another short speaker in the
            # exchange as well as voice activity in the proposed reply.
            adjacent = any(other and other != cam and 2 <= stop-start <= 6 and
                           (0 <= start-b <= 5 or 0 <= a-stop <= 5)
                           for start, stop, other in turns[max(0,n-1):n+2])
            if not adjacent or max(x[6] for x in beats[a:b]) < .45:
                continue
            # A single ambiguous voice bin embedded in unbroken speech
            # cannot justify displacing both neighbouring speakers.
            if (b-a == 2 and a and b < len(beats) and voices[a-1] in beats[a-1][1]
                    and voices[b] in beats[b][1] and min(beats[a-1][6], beats[b][6]) > .40):
                continue
        if any(getattr(x[7], "protected", cam) != cam for x in beats[a:b]):
            continue
        gain = 8. if confirmed else 3. if counts[cam] <= .15 * windows else 1.5
        gain *= min(1., 4/(b-a))
        for i in range(a, b):
            x = beats[i]
            x[4][cam] += gain
            if confirmed:
                beats[i] = (*x[:7], _Reply(x[7], cam))
        if a:
            lead = beats[a-1]
            if (cam in lead[1] and getattr(lead[7], "protected", cam) == cam
                    and (voices[a-1] not in lead[1] or lead[6] < .35)):
                lead[4][cam] += .6 * gain


def choose(beats):
    """Optimize integer frame ages across analysis boundaries; no new candidates."""
    prev,history = {},[]
    for i, (_,pool,a,b,scores,speaker,voiced,motion) in enumerate(beats):
        duration = b-a
        frames = round(30*duration)
        curr,link = {},{}
        for cam in pool:
            if not prev:
                curr[cam,frames] = scores[cam]*duration
                continue
            handoff = speaker==cam and beats[i-1][5]!=cam
            departure = speaker!=cam and beats[i-1][5]==cam
            for key,total in prev.items():
                last,age = key
                if cam==last:
                    elapsed = age+frames
                    grace = 8. if speaker==cam else 5.9
                    penalty = duration*(max(0., elapsed/30-grace)*.43 +
                                        max(0., elapsed/30-11.4)*3.5)
                else:
                    elapsed = frames
                    # Prefer pauses and genuine handoffs. Do not force a flash
                    # to cover a one-syllable backchannel.
                    penalty = 1.25+1.45*voiced-(1.2 if handoff else 0.)
                    # Avoid entering a reaction at its peak or leaving before
                    # the listener has settled. Speaker motion is already zero.
                    end = beats[i-1][7].get(last,0.)
                    penalty += 4.*(end+motion.get(cam,0.))
                    if speaker == beats[i-1][5]:
                        if last!=speaker and end>.20:
                            penalty += 2.4
                        if cam!=speaker and i+1<len(beats):
                            penalty += 2*beats[i+1][7].get(cam,0.)
                    if departure:
                        penalty += 1.
                    if age<60:
                        penalty += 9.*(60-age)/30
                v = total+duration*scores[cam]-penalty
                candidate = (cam,min(450,elapsed))
                if v>curr.get(candidate,float("-inf")):
                    curr[candidate],link[candidate] = v,key
        prev = curr
        history.append(link)
    final = beats[-1][5]
    key=max(prev,key=lambda k:prev[k]-max(0,60-k[1])*.25
            -(4. if final in beats[-1][1] and k[0]!=final else 0.))
    chosen=[]
    for link in reversed(history):
        chosen.append(key[0])
        key=link.get(key)
    return bridge(beats,anticipate(beats,chosen[::-1]))
