from configs import local
from backend import projects
from algorithms.detection.body_models import BodyModels
from algorithms.detection.reid import BodyIndex
from algorithms.detection.faces import FaceIndex
import json,sys,cv2,time,shutil
cv2.setNumThreads(2)
out=local.CACHE/'temp'/'realrun'
src=local.PROJECTS/'d09c0db1b88e4293'/'raw'
tag=sys.argv[1]
dest=out/tag
dest.mkdir(exist_ok=True,parents=True)
doc=projects.make(tag,'对比测试')
sources=[('v1','主片','main',str(src/'main.mp4')),('v2','备用','alt',str(src/'alt.mp4'))]
if 'extra' in sys.argv:sources.append(('v3','备用二','alt',str(out/'extra.mp4')))
t=time.monotonic()
def progress(p,m):
    if p>=progress.f+.045 or p>=1:
        print(round(time.monotonic()-t,1),round(p,3),m,flush=True)
        progress.f=p
progress.f=-1
projects.ingest(doc,sources,dest,FaceIndex(dest),progress,bodies=BodyIndex(dest,BodyModels()))
(dest/'doc.json').write_text(json.dumps(doc,ensure_ascii=False),encoding='utf-8')
print(len(doc['people']),len(doc['shots']))
for s in doc['shots']:print(s['id'],s['start'],s['end'],s['people'],[(b['person'],b['method']) for b in s.get('bodies',[])])
