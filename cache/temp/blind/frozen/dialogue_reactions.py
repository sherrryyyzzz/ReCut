"""Refine approved listener inserts on the existing speech and motion grid."""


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
            # Return to the speaker once the gesture has settled. Do not
            # lose the approach, or create a very long following close-up.
            while (times[stop-1]-times[a] >= 2.7999 and times[end]-times[stop-1] <= 12.0001
                   and motion[stop-1-a] < .10):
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
        if (times[start]-times[lo] < 1.9999 or times[end]-times[stop] < 1.9999
                or times[start]-times[lo] > 12.0001 or times[end]-times[stop]>12.0001
                or times[stop]-times[start] < 1.9999):
            continue
        proposed = [speaker]*(start-lo)+[listener]*(stop-start)+[speaker]*(end-stop)
        if all(cam in beat[1] for cam,beat in zip(proposed,beats[lo:end])):
            result[lo:end] = proposed
            edges[i:i+2]=[start,stop]
    return result
