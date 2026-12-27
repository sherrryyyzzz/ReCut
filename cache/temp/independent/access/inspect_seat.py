from pathlib import Path
from scripts import independent_meeting as meet,turn_meeting as tm
from scripts.independent_lock import verify,digest,WORK,OUT
from unittest.mock import patch
from contextlib import ExitStack
import cv2,json
cv2.setNumThreads(2)
assert verify()==tm.read(OUT/"sealed.json")["freeze"]
tm.WORK,tm.FOLDER,tm.OUT=WORK,meet.FOLDER,OUT
doc=tm.load("seat",meet.FOLDER)
cams={v["id"]:Path(v["source"]).stem for v in doc["videos"]}
cams[""]=cams["v1"]
print(cams)
d=tm.dialogue
ev={}
stages={}
def observe(group,signals):
 for x in original(group,signals):
  _,pool,a,b,t,e,m=x
  ev[round(t,4)]={cams[k]:list(v) for k,v in {**e,"":m}.items()}
  yield x
original=d._samples
def record(original,name):
 def fn(*args):
  result=original(*args)
  if name=="map":
   fam,e,m=args
   print("missing mappings",result)
   print("movement",[(cams[c],len(rows:= [row[c] for row in m.values() if c in row]),sum(v[1] for v in rows),sum(row.get(c,0)>.2 for row in e.values())) for c in ["","v2","v3","v4"]])
   print('families',[(len(ks),[round(sum(e[k].get(c,0) for k in ks)/len(ks),3) for c in ['v2','','v3','v4']]) for ks in fam])
  else:
   stages[name]={int(k):cams.get(v) for k,v in result.items()}
  return result
 return fn
with ExitStack() as stack:
 stack.enter_context(patch.object(d,"_samples",observe))
 for mod,func,name in [(d.dialogue_turns,'infer','local'),(d.dialogue_memory,'recover','memory'),(d.dialogue_replies,'resolve','replies'),(d.dialogue_fallback,'recover','fallback'),(d.dialogue_fallback,'_map_missing','map')]:
  stack.enter_context(patch.object(mod,func,record(getattr(mod,func),name)))
 _,info=tm.edit(doc)
assert info["speakers"]==tm.read(OUT/"after.json")["speakers"]
result=dict(ev=ev,stages=stages,cams=cams)
(WORK/"access"/"diagnostics.json").write_text(json.dumps(result),encoding="utf8")
from collections import defaultdict
from scripts.score_turns import intersection
refs=tm.read(OUT/"labels.json")["exclusive"]
refs=[r for r in refs if r["agent"]=="A"]
for name,results in stages.items():
 sums=defaultdict(float)
 for ref in refs:
  for i in range(120):
   sums[results.get(i)] += intersection(ref,dict(start=i*.8,end=(i+1)*.8))
 print(name,{k:round(v,3) for k,v in sums.items()})
print(len(ev))
for who in "ABCD":
 slots={k:sum(intersection(r,dict(start=k,end=k+.4)) for r in refs) for k in ev}
 present=[(k,v[who]) for k,v in ev.items() if who in v and slots[k]>1e-5]
 print(who,'present',len(present),[round(sum(slots[k]*v[i] for k,v in present)/40.32,4) for i in range(3)],'covered, conf>=.25,lip>0,lip>=.36,top lip',*[round(sum(slots[k] for k,v in present if cond(k,v)),3) for cond in [lambda k,v:True,lambda k,v:v[2]>=.25,lambda k,v:v[0]>0,lambda k,v:v[0]>=.36,lambda k,v:v[0]>=.36 and v[0]-max(a[0] for kk,a in ev[k].items() if kk!=who)>=.1]])
print('times',[(k,round(v.get('A',[0])[0],2),round(v.get('D',[0])[0],2)) for k,v in ev.items() if slots[k]>1e-5][:15])
from scripts import independent_meeting as m
from algorithms.optimization import dialogue_signal as s
import cv2, numpy as np
from unittest.mock import patch
cv2.setNumThreads(2)
doc=m.tm.load('seat',m.FOLDER)
cam='v2'
raw=sorted([(r["start"],r["id"],s._observations(r)) for r in doc["shots"] if r["video"]==cam and s._observations(r)])
file=s._local(m.FOLDER,next(v["proxy"] for v in doc["videos"] if v["id"]==cam),r'proxy/[A-Za-z0-9_-]+\.mp4')
labels=m.tm.read(m.OUT/"labels.json")
refs=[r for r in labels["exclusive"] if r["agent"]=="A"]
origin={sid:start for start,sid,_ in raw}
stats={}
def collect(g,orig,idx):
 def fn(*args):
  out=orig(*args)
  stats.setdefault(g,[]).append(out)
  return out
 return fn
with patch.object(s,"_obstruction",collect("obs",s._obstruction,0)),patch.object(s,"_mouth",collect("mouth",s._mouth,0)),patch.object(s,"_register",collect("reg",s._register,0)):
 result=s._scan(file,tuple(raw))
values=[score for sid,rows in result.items() for t,*_,score in rows if score is not None and any(r['start']<=origin[sid]+t<r['end'] for r in refs)]
print('A solo points',len(values),'positive',sum(v>0 for v in values),'>0.18',sum(v>.18 for v in values),'max',max(values))
print('obs',sum(stats['obs']),len(stats['obs']),'mouth',sum(int(v!=None) for v in stats['mouth']),len(stats['mouth']),'reg>0.18',sum(x is not None and x>.18 for x in stats['reg']),len(stats['reg']))
