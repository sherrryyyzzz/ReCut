"""Find 90-second excerpts with many balanced speaker turns. Not an editing signal."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from words import read,evaluate,ROOT
from reaction_labels import reaction_times
import json


def sample(name,a,b):
    agents, words = read(name)
    options=[]
    for start in range(a,b-89):
        rec = evaluate(agents,words,start,start+90)
        solo=rec['solo']
        total=sum(solo.values())
        if not total: continue
        pct = {p:round(100*t/total,1) for p,t in solo.items()}
        score = (min(solo.values()),min(rec['switches'],15),total)
        options.append((score,start,rec,pct))
    _,start,rec,pct=max(options)
    rec = reaction_times(name,start,start+90)
    name=f'{name}_{start}_{start+90}'
    (ROOT/(name+'.json')).write_text(json.dumps(rec,indent=2),'utf8')
    print(name,rec['switches'],rec['solo'],pct,rec['overlap'],rec['quiet'])
    return rec

if __name__=='__main__':
    sample('IS1000a',470,570)
    sample('IS1000a',470,1500)
    sample('ES2003a',0,1080)
    sample('ES2008a',0,1020)
