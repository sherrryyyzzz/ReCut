"""Refine approved listener inserts on the existing speech and motion grid."""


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


def refine(beats, cuts):
    """Keep quiet holds and center an existing cutaway on the listener's response."""
    result = list(cuts)
    times = [0.]
    for beat in beats:
        times.append(times[-1]+beat[3]-beat[2])
    edges = _quiet_holds(beats, result, times)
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
