from configs import local
from backend import projects
from algorithms.video.engine import export_video
from scripts.check_screening import check
from pathlib import Path
import json,cv2,sys,time,copy
cv2.setNumThreads(2)
runs=Path(__file__).parent
mode=sys.argv[1]
folder=runs/mode
folder.mkdir(exist_ok=True)
original=projects.get('2973817be04144b3')
jobs=[]
for pid in (sys.argv[3:] or ['p1','p4','p6','p22']):
 doc=copy.deepcopy(original)
 doc['settings'].update(blocked=[pid],mosaic=[pid])
 start=time.perf_counter()
 shots,plan=projects.decisions(doc)
 print(pid,round(time.perf_counter()-start,2),flush=True)
 summary=[]
 for n,(s,c) in enumerate(zip(shots,plan),1):
  masks=c.get("mosaic",[])
  summary.append(dict(i=n,start=s['start'],end=s['end'],action=c['action'],use=c['use'],absent=c.get('mosaic_absent'),m=masks,review=c.get('mosaic_review'),link=c.get('mosaic_links')))
  if masks:
   print(n, 'guard',s.get('guard_reason','-'),'hold',s.get('hold_ids',{}), 'link',c.get('mosaic_links',{}).get(pid,{}).get('target','-'), 'full', int(c['mosaic_full']),int(c['mosaic_partial']), 'mid',[[round(v,2) for v in m[len(m)//2][1:]] for m in masks],flush=True)
 (folder/(pid+'.json')).write_text(json.dumps(summary),encoding='utf8')
 jobs.append((pid,doc,projects.clips_for(doc,'main')))
if 'render' in sys.argv[2]:
 for pid,doc,clips in jobs:
  dest=folder/(pid+'.mp4')
  print('render',dest, time.asctime(),flush=True)
  export_video(clips,dest,lambda *_:None)
if 'check' in sys.argv[2]:
 for pid,doc,clips in jobs:
  dest=folder/(pid+'.mp4')
  report=check(doc,dest)
  (folder/(pid+'-check.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
  print('check',pid,report['ok'],report['picture']['mismatches'],report['audio']['max_abs_offset_ms'],time.asctime(),flush=True)
