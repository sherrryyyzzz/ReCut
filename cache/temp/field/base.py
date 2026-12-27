from configs import local
from algorithms.video import engine as e
from backend import projects
from algorithms.detection.body_models import BodyModels
from algorithms.detection.reid import BodyIndex
from algorithms.detection.faces import FaceIndex
import json,sys,cv2,time,subprocess
cv2.setNumThreads(2)
base=local.CACHE/'temp'/'field'
def ff(*opts):
    subprocess.run([*e._base(),'-loglevel','error',*map(str,opts)],cwd=base,env=e._child_env(),creationflags=e._FLAGS,check=True)
def single(out, cam, start, end, sound='Mix-Headset'):
    ff('-threads','2','-i',f'IN1002.{cam}_orig.avi','-i',f'IN1002.{sound}.wav','-ss',start,'-t',round(end-start,4),'-map','0:v','-map','1:a','-vf','crop=704:560:8:8,scale=720:540:flags=lanczos,setsar=1,eq=gamma=1.06','-af','highpass=f=80,acompressor=threshold=0.1:ratio=3:attack=4:release=180:makeup=1.9,alimiter=limit=0.90:level=0:latency=1',*e._H264,'-crf','16','-g','50',*e._AAC,'-movflags','faststart',out)
    print(out,e._probe(base/out),flush=True)
def run(tag,items):
    dest=base/tag
    dest.mkdir(exist_ok=True,parents=True)
    doc=projects.make(tag,'对比测试')
    sources=[(f'v{i+1}',name,'alt' if i else 'main',str(base/name)) for i,name in enumerate(items)]
    t=time.monotonic()
    def progress(p,m):
        if p>=progress.f+.04 or p>=1:
            print(round(time.monotonic()-t,1),round(p,3),m,flush=True)
            progress.f=p
    progress.f=-1
    projects.ingest(doc,sources,dest,FaceIndex(dest),progress,bodies=BodyIndex(dest,BodyModels()))
    (dest/'doc.json').write_text(json.dumps(doc,ensure_ascii=False),encoding='utf-8')
    print(doc['sync_reports'])
    for s in doc['shots']:print(s['id'],s['start'],s['end'],s['people'],[(b['person'],b['method']) for b in s.get('bodies',[])])
if __name__=='__main__':
    if sys.argv[1]=='alone':
        single('left.mp4','L',3.2,99.2)
        run('first',['left.mp4'])
    else: run(sys.argv[1],sys.argv[2:])
