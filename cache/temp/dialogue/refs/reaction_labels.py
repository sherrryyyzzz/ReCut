"""AMI independent labels for evaluating active listeners, no planner inputs."""
from pathlib import Path
import argparse
import json
import sys
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import words


def reaction_times(meeting,start,end):
    out=words.evaluate(*words.read(meeting),start,end)
    out.update(gestures=[],focus=[],laughs=[],offscreen=[],focus_known=[],head_known=[])
    for p in out['camera']:
        for kind in ('head','foa','words'):
            path=ROOT/f'{meeting}.{p}.{kind}.xml'
            if not path.exists():continue
            for item in ET.parse(path).getroot():
                if not item.get('starttime')or not item.get('endtime'):continue
                a,b=max(float(item.get('starttime')),start),min(float(item.get('endtime')),end)
                if b<=a:continue
                e=dict(agent=p,start=round(a-start,3),end=round(b-start,3))
                if kind=='head':
                    if item.get('type')=='off_camera':
                        out['offscreen'].append(e)
                        continue
                    if item.get('type') in ('unspecified',None):continue
                    out['head_known'].append(e.copy())
                    if item.get('type')=='no_comm_head':continue
                    e.update(form=item.get('form'),kind=item.get('type'))
                    out['gestures'].append(e)
                elif kind=='foa' and item.get('type')=='place':
                    out['focus_known'].append(e)
                elif kind=='foa' and item.get('type')=='person':
                    target=item.get('nxt_agent')
                    if target not in out['camera']or target==p:continue
                    out['focus_known'].append(e.copy())
                    e.update(looks_at=target)
                    out['focus'].append(e)
                elif kind=='words'and item.tag=='vocalsound' and item.get('type')=='laugh':
                    out['laughs'].append(e)
    for group in ('gestures','offscreen','laughs','focus','focus_known','head_known'):
        out[group].sort(key=lambda r:r['start'])
    return out


def save(meeting,start,end):
    rec=reaction_times(meeting,start,end)
    f=ROOT/f'{meeting}_{start:g}_{end:g}.json'
    f.write_text(json.dumps(rec,indent=2),encoding='utf8')
    print(f.name,rec['switches'],rec['solo'])
    for key in ('gestures','offscreen','laughs','focus'):
        print(key,len(rec[key]))
        if key!='focus':print(' '.join(f"{d['agent']} {d['start']}-{d['end']} {d.get('form') or ''}" for d in rec[key]))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('meeting')
    parser.add_argument('start',type=float)
    parser.add_argument('end',type=float)
    args=parser.parse_args()
    save(args.meeting,args.start,args.end)
