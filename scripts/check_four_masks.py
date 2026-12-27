"""Score the four separate 96 s runs against independent face-core annotations.

The input is 25 fps. Score the planned geometry at exact source timestamps,
then check_screening verifies each encoded MP4 on the separate 30 fps clock.
Keep these fixtures outside the editing pipeline.
"""
from pathlib import Path
from collections import Counter
import argparse
import json
import numpy as np

from scripts.check_field import CUTS
from scripts.check_screening import _mask_area

PEOPLE = ('p1','p4','p6','p22')
WIDTH, HEIGHT, HZ = 720, 540, 25


def boxes(shot, t):
    for j, path in enumerate(shot['m']):
        if shot['absent'] and any(a <= t < b for a,b in shot['absent'][j]):
            continue
        y,x = _mask_area(path, t, WIDTH, HEIGHT)
        yield (x.start, y.start, x.stop, y.stop)


def coverage(face, rects):
    x,y,u,v = face
    visible = np.zeros((v-y,u-x), bool)
    for a,b,c,d in rects:
        if max(x,a) < min(u,c) and max(y,b) < min(v,d):
            visible[max(y,b)-y:min(v,d)-y, max(x,a)-x:min(u,c)-x] = True
    return float(visible.mean())


def score(plan, pid, labels):
    extra = {n for i in (2,6,15,16,18)
             for n in range(round(CUTS[i-1]*HZ),round(CUTS[i]*HZ)) if n%10==5}
    frames = sorted(set(range(0, 2400, 10)) | {round(t*HZ) for t in CUTS[:-1]} | extra)
    assert sorted(map(int,labels)) == frames
    assert len(plan) == len(CUTS)-1
    counts = Counter()
    failures = []
    full = []
    for i,shot in enumerate(plan):
        a,b = CUTS[i:i+2]
        assert shot['start']==a and shot['end']==b and shot['use']==f'v1_s{i+1}'
        assert shot['action'] in ('keep','mosaic')
        counts['masked_shots'] += bool(shot['m'])
        for n in range(round(a*HZ),round(b*HZ)):
            rects = list(boxes(shot, round(n/HZ-a,6)))
            whole = any((u-x)*(v-y) >= .95*WIDTH*HEIGHT for x,y,u,v in rects)
            if whole:
                if full and full[-1][1] == n:
                    full[-1][1] += 1
                else:
                    full.append([n,n+1])
            if str(n) not in labels:
                continue
            people = labels[str(n)]
            own = people.get(pid)
            other = {who:coverage(face,rects) for who,face in people.items() if face and who!=pid}
            ratio = coverage(own,rects) if own else None
            miss = bool(own and ratio < .90)
            spill = [who for who,r in other.items() if r >= .50]
            counts['target'] += bool(own)
            counts['miss'] += miss
            counts['under_half'] += bool(own and ratio < .50)
            counts['partial'] += bool(own and .90 <= ratio < 1)
            counts['bystander'] += len(other)
            counts['collateral'] += len(spill)
            counts['partial_spill'] += sum(.1<=r<.5 for r in other.values())
            counts['local_spill'] += len(spill) if not whole else 0
            counts['full_samples'] += whole
            counts['full_target'] += bool(whole and own)
            if miss or spill or whole or (own and ratio<1) or any(.1<=r<.5 for r in other.values()):
                failures.append(dict(shot=i+1,frame=n,time=n/HZ,full=whole,miss=miss,
                                     target=round(ratio,3) if own else None,spill=spill,
                                     others={k:round(r,3) for k,r in other.items() if r>.0}))
    return dict(**counts, full_seconds=sum(v-u for u,v in full)/HZ,
                full_intervals=[[u/HZ,v/HZ] for u,v in full], events=failures)


def evaluate(folder):
    labels = json.loads(Path(__file__).with_name('four_faces.json').read_text('utf8'))
    return {pid:score(json.loads((folder/(pid+'.json')).read_text('utf8')),pid,labels)
            for pid in PEOPLE}


def current():
    """Replan on independent copies. Never send evaluation labels to the planner."""
    import copy
    import cv2
    from backend import projects
    cv2.setNumThreads(2)
    original=projects.get('2973817be04144b3')
    if original['rev']!=1:
        raise ValueError('工程已有改动，请改用归档方案核查')
    plans={}
    for person in PEOPLE:
        doc=copy.deepcopy(original)
        doc['settings'].update(blocked=[person],mosaic=[person])
        shots,plan=projects.decisions(doc)
        source={s['id']:s for s in shots}
        plans[person]=[dict(start=source[c['id']]['start'],end=source[c['id']]['end'],
                            action=c['action'],use=c['use'],absent=c.get('mosaic_absent'),
                            m=c.get('mosaic',[])) for c in plan]
    labels=json.loads(Path(__file__).with_name('four_faces.json').read_text('utf8'))
    return {pid:score(plan,pid,labels) for pid,plan in plans.items()}


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--folder',type=Path,help='保存四份打码轨迹的目录')
    source.add_argument('--current',action='store_true',help='用已有工程重新计算方案，不写回工程')
    parser.add_argument('--events',action='store_true')
    args=parser.parse_args()
    report=current() if args.current else evaluate(args.folder)
    if not args.events:
        for result in report.values():
            result.pop('events')
    print(json.dumps(report,ensure_ascii=False,indent=2))

