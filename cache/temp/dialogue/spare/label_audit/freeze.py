"""Manual evaluation annotations declared before viewing edits. Excerpt clock only."""
from datetime import datetime
from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent
src=root.parent/'panel96-cfr.mp4'
spans=dict(A=[[0,.22],[.74,3.32],[3.64,5.96],[6.54,8.86],[9.76,10.36],[11.64,12.90],[13.34,15.02]],
           B=[[59.38,60.58],[61.46,61.84]],
           C=[[62.66,69.44],[70.04,70.84],[71.14,79.46],[79.88,86.62],[86.96,93.22],[93.72,96.0]],
           D=[[16.18,25.90],[26.30,34.22],[34.58,37.04],[37.32,40.98],[41.32,47.46],[47.84,52.06]])
events=[
('D',5.60,6.68,'turn','Turns to screen right and returns'),
('D',6.88,10.12,'smile','Mouth corners rise, broad grin while leaning back'),
('B',12.28,13.52,'smile','Expression changes from closed lips to visible smile'),
('C',12.84,15.00,'smile','Mouth corners rise and cheeks lift'),
('D',13.40,15.04,'turn','Looks down to screen right then raises face'),
('C',24.08,25.24,'nod','Short repeated vertical dips, then settles'),
('C',29.28,33.08,'nod','Repeated down-up motion, several dips counted as a single bout'),
('C',34.60,35.96,'nod','Repeated small dips'),
('C',40.92,43.84,'smile','Cheeks lift, smile fades back'),
('C',45.52,46.36,'lift','Raises chin and returns'),
('C',50.80,51.92,'turn','Raises and tilts head then looks down'),
('D',64.64,65.60,'turn','Looks up to screen right and returns'),
('D',71.72,73.60,'turn','Turns to screen right and returns'),
('D',76.24,78.20,'smile','Clear smile with head tilted'),
('D',77.20,77.80,'nod','Distinct dip and rebound during smile'),
('B',77.00,78.80,'smile','Smiles and leans sideways then returns'),
('D',81.32,85.52,'nod','Series of down-up movements including raised brows'),
]
def write(p,a,b,**extra):
 return dict(agent=p,start=a,end=b,**extra)
by_time=sorted([write(p,a,b)for p in spans for a,b in spans[p]],key=lambda r:r['start'])
assert all(f['end']<=g['start']for f,g in zip(by_time,by_time[1:]))
seconds={p:round(sum(b-a for a,b in t),2)for p,t in spans.items()}
uncertain=[[10.36,11.64]]
gaps=[]
for f,g in zip(by_time,by_time[1:]):
 if [f['end'],g['start']]not in uncertain:gaps.append([f['end'],g['start']])
d=dict(source='panel96-cfr.mp4',sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
       origin=0,duration=96,fps=25,frames=2400,clock='excerpt seconds, half-open',
       labels='local manual estimates of speech and visible movement; not official transcript or gaze annotations',
       camera={p:f'Closeup{i+1}' for i,p in enumerate('ABCD')},spoken=spans,
       exclusive=by_time,total=seconds,solo=seconds,unknown=uncertain,unscored_gaps=gaps,
       quiet=round(sum(b-a for a,b in gaps),2),overlap=0,confirmed_overlap_only=True,switches=3,
       gestures=[write(p,a,b,form=kind,kind=kind,note=note)for p,a,b,kind,note in events],
       head_known=[],focus=[],focus_known=[],laughs=[],offscreen=[],
       ui_focus=[write('A',0,16.32),write('D',16.32,59.56),write('B',59.56,63.12),write('C',63.12,96)],
       frozen_before_product_review=datetime.now().astimezone().isoformat(timespec='seconds'))
assert all(not any(x<b and y>a for x,y in spans[p])for p,a,b,_,_ in events)
target=root.parent/'panel_labels.json'
with target.open('x',encoding='utf8')as f:json.dump(d,f,indent=2)
print(d['solo'],d['quiet'],len(events),hashlib.sha256(target.read_bytes()).hexdigest())
