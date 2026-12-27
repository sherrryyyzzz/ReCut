"""Independent evaluation only. No transcripts, names or voices are exported."""
from pathlib import Path
from xml.etree import ElementTree as ET
import argparse
import json

ROOT = Path(__file__).resolve().parent


def read(meeting):
    agents = json.loads((ROOT/'cameras.json').read_text(encoding='utf8'))[meeting]
    words = {}
    for p, meta in agents.items():
        rows = ET.parse(ROOT/f'{meeting}.{p}.words.xml').iterfind('w')
        times = [(round(100*float(row.get('starttime'))), round(100*float(row.get('endtime'))))
                 for row in rows if not row.get('punc') and row.get('starttime') and row.get('endtime')]
        words[p] = sorted((a,b) for a,b in times if b > a)
    return agents,words


def compact(intervals):
    result = []
    for start,stop in intervals:
        if not result or start>result[-1][1]:
            result.append([start,stop])
        else:
            result[-1][1]=max(result[-1][1],stop)
    return result


def evaluate(agents, words, start, end):
    x, y = round(100*start), round(100*end)
    def seconds(u): return round((u-x)/100,2)
    intervals = {p: [(max(x,a),min(y,b)) for a,b in t if x < b and a < y]
                 for p,t in words.items()}
    merged = {p:compact(rows) for p,rows in intervals.items()}
    marker = {i for rows in merged.values() for row in rows for i in row}
    bounds = sorted(marker|{x,y})
    exclusive = []
    solo = dict.fromkeys(agents,0)
    overlap,quiet = 0,0
    for a,b in zip(bounds,bounds[1:]):
        active = [p for p,rows in merged.items() if any(u<=a<v for u,v in rows)]
        if len(active)==1:
            solo[active[0]]+=b-a
            exclusive.append(dict(agent=active[0],start=seconds(a),end=seconds(b)))
        elif len(active)>1:
            overlap+=b-a
        else: quiet+=b-a
    switches = sum(a['agent']!=b['agent'] for a,b in zip(exclusive,exclusive[1:]))
    covered = {p:sum(b-a for a,b in rows)/100 for p,rows in merged.items()}
    return dict(origin=start,duration=seconds(y),
                camera={p:d["camera"] for p,d in agents.items()},
                total=covered,solo={p:v/100 for p,v in solo.items()},
                overlap=overlap/100,quiet=quiet/100,switches=switches,
                exclusive=exclusive,
                spoken={p:[[seconds(a),seconds(b)] for a,b in rows] for p,rows in merged.items()},
                words={p:[[seconds(a),seconds(b)] for a,b in rows] for p,rows in intervals.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('meeting')
    parser.add_argument('start',nargs='?',type=float,default=0.)
    parser.add_argument('end',nargs='?',type=float,default=140.)
    args=parser.parse_args()
    data=read(args.meeting)
    rec=evaluate(*data,args.start,args.end)
    target=ROOT/f'{args.meeting}_{args.start:g}_{args.end:g}_words.json'
    target.write_text(json.dumps(rec,indent=2),encoding='utf8')
    print(target.name)
    print({key:r for key,r in rec.items()if key not in {'exclusive','words','spoken'}})
    print('Turns relative to excerpt',rec['exclusive'])
    print('Word intervals absolute',[(u+args.start,v+args.start,p) for p,t in rec['spoken'].items()for u,v in t])
