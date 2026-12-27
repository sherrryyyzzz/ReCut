"""Refine approved listener inserts on the existing speech and motion grid."""


from statistics import median


def _reversal(a, b, c, d):
    """Distance supported by both legs of an out-and-back movement."""
    return min(a-b,c-b,c-d) if c>b else min(b-a,b-c,d-c)


def _pulses(track):
    """Look for a lean followed by two turning points on a single head track."""
    for i in range(2,len(track)-2):
        # A 200-400 ms response can disappear after the 800 ms smoothing.
        # Requiring two separate turns helps reject a single bad box.
        local = track[i-2:i+3]
        if not all(.06<=b[0]-a[0]<=.16 for a,b in zip(local,local[1:])):
            continue
        t,x,y,w,h = local[1]
        ends = local[:2]+local[-2:]
        strength = max(_reversal(*(r[1] for r in ends))/w,
                       _reversal(*(r[2] for r in ends))/h)
        if not .01<=strength<=.22:
            continue
        # Ignore ongoing pans, jumps, and motions without a settled endpoint.
        window = [r for r in track[max(0,i-32):i+9] if t-2.4<=r[0]<=t+.6]
        if (window[-1][0]-t<.4 or t-window[0][0]<1.5 or
                any(b[0]-a[0]>.23 for a,b in zip(window,window[1:]))):
            continue
        prev = [r for r in window if r[0]<t-.8]
        tail = [r for r in window if r[0]>t+.22]
        if len(prev)<5 or len(tail)<2:
            continue
        u,v = median(r[1] for r in tail),median(r[2] for r in tail)
        lean = max(abs(median(r[1] for r in prev)-u)/w,
                   abs(median(r[2] for r in prev)-v)/h)
        if .06<=lean<=1.5 and max(abs(x-u)/w,abs(y-v)/h)<=.10:
            yield t,lean,strength


def gestures(raw):
    """Preserve short head reversals following a change in posture."""
    result = {}
    for shot in raw:
        view = shot.get("view") or {}
        tracks = shot.get("tracks",{})
        if (shot.get("exclude") or shot.get("distant_group") or view.get("cuts")!=0
                or view.get("simultaneous")!=1 or len(tracks)!=1):
            continue
        key,track = next(iter(tracks.items()))
        if len(shot.get("observed",{}).get(key,()))<8:
            continue
        rows = [(t,x+w/2,y+h/2,w,h) for t,x,y,w,h in track
                if w>=.09 and h>=.16 and min(x,y,1-x-w,1-y-h)>=0]
        cues = list(_pulses(rows))
        if cues:
            result[shot["id"]] = cues
    return result


class _Response(dict):
    """Carry a selected gesture through anticipation without adding a camera."""

    def __init__(self, motion, cam):
        super().__init__(motion)
        self.protected = cam
        self[cam] = max(.65,self.get(cam,0.))


def _listener_sequence(samples, beats, cues):
    """Preserve adjacent reactions while a voice is out of frame.

    A posture change alone might be a reframe. Require a head reversal,
    strong response evidence on the coarser grid, and a stable listening
    interval. Leave visible handoffs with supporting lip evidence intact.
    """
    next_free = 0
    for i in range(6,len(beats)-3):
        if i<next_free:
            continue
        lead = beats[i-6:i-1]
        if (any(x[5] in x[1] for x in lead)
                or sum(x[5] is not None for x in lead)<4):
            continue
        _,pool,a,b,_,evidence,_ = samples[i]
        insert = beats[i-3:i+3]
        choices = []
        for cam,(sid,_) in pool.items():
            if evidence.get(cam,(0.,0.))[1]<.7 or not any(
                    a<=t<b and lean>=.25 and strength>=.02
                    for t,lean,strength in cues.get(sid,())):
                continue
            if any(cam not in x[1] or (x[5] in x[1] and x[5]!=cam and
                    samples[j][-2][x[5]][0]>=.25) for j,x in enumerate(insert,i-3)):
                continue
            choices.append(cam)
        if len(choices)!=1:
            continue
        cam = choices[0]
        # Let an earlier response settle before the next one. These bonuses
        # influence the duration optimizer without forcing another cut.
        prior = lead[:3]
        for other in prior[0][1]:
            if other!=cam and sum(x[7].get(other,0.)>=.45 for x in prior)>=2:
                for x in prior:
                    if other in x[1]:
                        x[4][other] += 4.
        for x in insert:
            x[4][cam] += 3.
        for j in (i-1,i):
            beats[j] = (*beats[j][:7],_Response(beats[j][7],cam))
        next_free = i+9


def capture(samples, beats, cues):
    """Reward one complete response during an otherwise stable longer turn."""
    if not cues:
        return
    _listener_sequence(samples,beats,cues)
    last = -15
    for i in range(8,len(beats)-8):
        if i-last<15:
            continue
        _,pool,a,b,*_ = samples[i]
        context = beats[i-8:i+9]
        speakers = {x[5] for x in context[:6]+context[-5:] if x[5] in x[1]}
        # Preserve short replies. Only give up speaker time if one visible
        # speaker is established on both sides of the proposed cutaway.
        if len(speakers)!=1 or any(sum(x[5] in speakers for x in side)<3
                                   for side in (context[:6],context[-5:])):
            continue
        insert = beats[i-2:i+4]
        best = None
        for cam,(sid,_) in pool.items():
            # The listener may also start a short reply during this shot.
            if cam==beats[i][5] or not all(cam in x[1] and
                    (x[5] not in x[1] or x[5] in speakers or x[5]==cam) for x in insert):
                continue
            for t,lean,strength in cues.get(sid,()):
                if not a<=t<b:
                    continue
                # A small reversal can support a hold during a pause. For a
                # running monologue require a much stronger physical response.
                if lean>=.45 and strength>=.02:
                    bonus = 9.
                elif beats[i][5] not in pool and sum(x[5] not in x[1] for x in insert)>=4:
                    bonus = 6.
                else:
                    continue
                candidate = bonus,strength,cam
                if best is None or candidate>best:
                    best = candidate
        if best:
            bonus,_,cam = best
            for x in insert:
                x[4][cam] += bonus
            for j in (i,i+1):
                beats[j] = (*beats[j][:7],_Response(beats[j][7],cam))
            last = i


def allow_recovery(samples, beats):
    """When the voice continues off-lip, keep a multi-part response together.

    Require a long unchanged speaker, a weak face signal for that speaker
    and repeated bursts by one continuously eligible listener. Let the
    normal duration and cut costs decide whether to use the insert.
    """
    first = 0
    while first < len(beats):
        who = beats[first][5]
        last = first+1
        while last < len(beats) and beats[last][5]==who:
            last += 1
        if (last-first>=20 and who in beats[first][1] and
                all(s[-2].get(who,(0.,0.,1.))[2]<.25 for s in samples[first:last])):
            for cam in sorted(beats[first][1]):
                if cam==who:
                    continue
                peaks = [j for j in range(first+6,last) if beats[j][7].get(cam,0.)>=.23]
                for i in range(len(peaks)):
                    run = [peaks[i]]
                    for j in peaks[i+1:]:
                        if j-run[-1]>4 or j-run[0]>13:
                            break
                        run.append(j)
                    if len(run)<6 or run[-1]-run[0]<8:
                        continue
                    a,b = run[0]-2,min(last,run[-1]+3)
                    if all(cam in beat[1] for beat in beats[a:b]):
                        for beat in beats[a:b]:
                            beat[4][cam] += 1.1
                        break
        first = last


def _runs(cuts):
    return [0] + [i for i in range(1, len(cuts)) if cuts[i] != cuts[i-1]] + [len(cuts)]


def _quiet_holds(beats, result, times):
    """Check the full combined length even for consecutive quiet inserts."""
    edges = []
    for end in _runs(result):
        edges.append(end)
        if len(edges) < 4:
            continue
        lo,a,b,end = edges[-4:]
        cam = result[lo]
        if (cam == result[b] and times[end]-times[lo] <= 12.0001
                and beats[a-1][5] == beats[b][5] == cam
                and all(x[5] is None and cam in x[1] and x[7].get(result[a],0.) < .12
                        for x in beats[a:b])):
            result[a:b] = [cam]*(b-a)
            del edges[-3:-1]
    return edges


def _earlier_pause(beats, result, times, edges):
    """Use the first quiet edge when switching between listening portraits."""
    for i in range(1,len(edges)-1):
        lo,at,end = edges[i-1:i+2]
        if (times[at-1]-times[lo]<1.9999 or times[end]-times[at-1]>12.0001
                or at+1>=end):
            continue
        incoming,outgoing = result[at],result[at-1]
        left,right = beats[at-1],beats[at]
        if (left[5] is None or left[5]!=right[5] or left[5] in left[1]
                or right[5] in right[1] or incoming not in left[1]
                or max(left[6],right[6])>.15):
            continue
        if (max(left[7].get(incoming,0.),left[7].get(outgoing,0.))>.1
                or left[4].get(incoming,-1.)<left[4].get(outgoing,0.)-.15):
            continue
        # Move a single grid step only when this shot contains a response.
        if any(x[7].get(incoming,0.)>=.4 for x in beats[at:min(at+5,end)]):
            result[at-1] = incoming
            edges[i] -= 1


def refine(beats, cuts):
    """Keep quiet holds and center an existing cutaway on the listener's response."""
    result = list(cuts)
    times = [0.]
    for beat in beats:
        times.append(times[-1]+beat[3]-beat[2])
    edges = _quiet_holds(beats, result, times)
    _earlier_pause(beats,result,times,edges)
    # Only retime a cutaway surrounded by a continuous identified turn.
    for i in range(1,len(edges)-2):
        lo,a,b,end = edges[i-1:i+3]
        speaker, listener = result[lo], result[a]
        if (speaker != result[b] or a-lo < 2 or end-b < 2
                or any(x[5] != speaker for x in beats[a-2:b+2])):
            continue
        motion = [x[7].get(listener,0.) for x in beats[a:b]]
        if max(motion)<.12:
            continue
        start,stop = a,b
        if times[b]-times[a] > 2.8001:
            # Several bursts may belong to one gesture. Reclaim a still
            # lead-in to fund the recovery of the last burst, keeping a
            # beat of approach. Leave an isolated peak's onset unchanged.
            bursts = sum(v >= .10 and (j == 0 or motion[j-1] < .10)
                         for j,v in enumerate(motion))
            while (bursts > 1 and times[start+1]-times[a] <= 1.6001
                   and times[b]-times[start+1] >= 2.7999
                   and times[start+1]-times[lo] <= 12.0001
                   and max(motion[start-a:start-a+2]) < .06):
                start += 1
            # Motion on the 800 ms analysis grid can end before the visible
            # recovery. Keep a beat after strong motion, or more when the lead-in
            # savings cover it without taking time away from the speaker.
            last = a+max(j for j,v in enumerate(motion) if v >= .10)
            sustained = sum(v >= .10 for v in motion) > 2
            settle = max(int(sustained and motion[last-a] >= .40),min(3,start-a))
            while (stop-1-last > settle and times[stop-1]-times[start] >= 2.7999
                   and times[end]-times[stop-1] <= 12.0001):
                stop -= 1
        else:
            # Favor a visible wind-up over an already still trailing frame.
            # In the absence of one, center the gesture in the existing cut.
            center = sum((j+.5)*v for j,v in enumerate(motion))/sum(motion)
            previous = beats[a-1][7].get(listener,0.)
            if previous >= .20 and motion[-1] < .01:
                shift = -1
            else:
                shift = max(-1,min(1,round(center-(b-a)/2)))
            if not shift or (motion[0] if shift > 0 else motion[-1]) >= .12:
                continue
            start,stop = a+shift,b+shift
            # A visible approach and a late response can straddle the
            # original cut. Keep the quiet ending when restoring the start.
            if shift < 0 and motion[-2] >= .40:
                stop = b
            # Let a strong movement settle when speech is about to pause.
            if (shift > 0 and max(motion[-2:]) >= .50 and end-b >= 7
                    and beats[b+2][5] == speaker and beats[b+2][6] < .80*beats[b][6]):
                stop += 1
        if (times[start]-times[lo] < 1.9999 or times[end]-times[stop] < 1.9999
                or times[start]-times[lo] > 12.0001 or times[end]-times[stop]>12.0001
                or times[stop]-times[start] < 1.9999):
            continue
        proposed = [speaker]*(start-lo)+[listener]*(stop-start)+[speaker]*(end-stop)
        if all(cam in beat[1] for cam,beat in zip(proposed,beats[lo:end])):
            result[lo:end] = proposed
            edges[i:i+2]=[start,stop]
    return result
