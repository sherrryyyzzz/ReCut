from pathlib import Path
from xml.etree import ElementTree as ET
import sys,json,hashlib
from datetime import datetime
src=Path('cache/temp/dialogue/refs')
dst=Path('cache/temp/turns/refs')
dst.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(src.resolve()))
from reaction_labels import reaction_times
m='ES2003a'; t0=0; t1=80
d=reaction_times(m,t0,t1)
d.update(meeting=m,annotation='AMI public manual 1.6.2',archive='ami_public_manual_1.6.2.zip',
       origin=t0,source_end=t1,clock='half-open seconds from start of excerpt; 0.00 means 0.00 in meeting files',
       frozen_at=datetime.now().astimezone().isoformat(timespec='seconds'),fps=25,
       word_note='Timed non-punctuation words only. No transcript, identity metadata or audio. Unlabeled intervals may include non-lexical speech or laughter.',
       head=[],foa=[])
for p in 'ABCD':
 for kind in ('head','foa'):
  fn=src/f'{m}.{p}.{kind}.xml'
  if not fn.exists():continue
  for r in ET.parse(fn).getroot():
   if not (r.get('starttime') and r.get('endtime')):continue
   a,b=max(t0,float(r.get('starttime'))),min(t1,float(r.get('endtime')))
   if not a<b:continue
   row=dict(start=round(a-t0,3),end=round(b-t0,3),agent=p,kind=r.get('type'))
   if r.get('form'): row['form']=r.get('form')
   if kind=='foa':
    if r.get('place'):row['place']=r.get('place')
    if r.get('nxt_agent'):row['looks_at']=r.get('nxt_agent')
   d[kind].append(row)
for kind in ('head','foa'):
 d[kind].sort(key=lambda x:(x['start'],x['agent']))
d['overlaps']=[];d['unlabeled']=[]
cuts=sorted({0,t1-t0}|{v for times in d['spoken'].values() for row in times for v in row})
for a,b in zip(cuts,cuts[1:]):
 active=[p for p,times in d['spoken'].items() if any(x<=a<y for x,y in times)]
 if not active:d['unlabeled'].append([a,b])
 if len(active)>1:d['overlaps'].append(dict(start=a,end=b,agents=active))
assert abs(sum(d['solo'].values())+d['overlap']+d['quiet']-(t1-t0))<1.e-6
assert abs(sum(r['end']-r['start']for r in d['overlaps'])-d['overlap'])<1.e-6
assert abs(sum(y-x for x,y in d['unlabeled'])-d['quiet'])<1.e-6
assert all(0<=r['start']<r['end']<=80 for k in ('exclusive','foa','head','focus','gestures','laughs','offscreen','head_known','focus_known')for r in d[k])
assert all(0<=a<b<=80 for k in ('spoken','words')for rows in d[k].values()for a,b in rows)
target=dst/'es.json'
with target.open('x',encoding='utf8')as f:json.dump(d,f,indent=2,ensure_ascii=False)
g=json.loads(target.read_text('utf8'));assert g==d
print(target,hashlib.sha256(target.read_bytes()).hexdigest())
for k in ('switches','total','solo','overlap','quiet','spoken','camera','offscreen','laughs'):print(k,d[k])
print([(k,len(d[k]))for k in ('exclusive','head','foa','gestures','focus')]);print('words',sum(len(t)for t in d['words'].values()))
print('short<=1.50',len([x for x in d["exclusive"]if x['end']-x['start']<=1.5]))
print('speaker-change',d['exclusive'])
