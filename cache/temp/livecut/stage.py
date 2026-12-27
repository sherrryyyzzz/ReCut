"""Local builder for the AMI ES2002a example. Run from ReCut using portable Python."""
import sys,subprocess,json,os,math
from pathlib import Path
from configs.local import ROOT,CACHE,PROJECTS,OUT
from algorithms.video import engine
from algorithms.detection.faces import FaceIndex
from backend import projects,privacy
import cv2
cv2.setNumThreads(2)
pid='d09c0db1b88e4293'
home=CACHE/'temp'/'livecut'
draft='low' in sys.argv
folder=home/'low' if draft else PROJECTS/pid
# Source in, primary picture, simultaneous alternate, topic.
grid=[
(56,'C','B','启动会开场'),
(63,'D','A','会议议程'),
(68.4,'W','A','邀请大家介绍自己'),
(72.4,'B','D','项目经理'),
(77.4,'A','B','工业设计'),
(81.6,'D','A','市场工作'),
(85.8,'C','B','用户界面'),
(89.4,'D','A','回应介绍'),
(93.4,'B','D','提出设计任务'),
(97,'C','A','登记出席'),
(100.6,'W','D','确认名单'),
(104,'B','A','全员到齐'),
(109,'C','D','回到产品设计'),
(113.6,'B','A','设计要求'),
(117.2,'A','B','总结任务')]
length=65
finish=121
names={'B':'项目经理','C':'界面设计师','A':'工业设计师','D':'市场专员','W':'会议室全景'}
camera={'A':'Closeup1','B':'Closeup4','C':'Closeup2','D':'Closeup3','W':'Corner'}
# crop centres are expressed in the original 720x576 coordinate system.
crops={'A':(372,351,574),'B':(342,335,604),'C':(384,337,534),'D':(332,304,566),'W':(336,260,402)}
def progress(p,m):
    if not hasattr(progress,'last') or p>=progress.last+.048 or p<progress.last or p>=1:
        print(f'{p:.1%}',m,flush=True)
        progress.last=p
def run(cmd):
    subprocess.run([*engine._base(),'-loglevel','error',*map(str,cmd)],cwd=home,env=engine._child_env(),creationflags=engine._FLAGS,check=True)
def raw(k):
    return home/(('small' if draft else '')+camera[k]+'.avi')
def check(k):
    src=raw(k)
    cap=cv2.VideoCapture(str(src),cv2.CAP_FFMPEG)
    n=0
    while cap.grab():n+=1
    cap.release()
    end=max([grid[i+1][0] if i<len(grid)-1 else finish for i,r in enumerate(grid) if k in r[1:3]])
    print(src.name,n/25,'required',end,flush=True)
    if n/25<end+.2:raise ValueError('Need additional frames in '+src.name)
def audio():
    sound=home/'audioMix-Lapel.wav'
    # Retain the actual speech. Smooth short ramps before and after names and C's turn.
    quiet=[(72.76,73.52),(77.96,78.84),(82.22,83.12),(85.80,89.06),(99.86,101.72)]
    gain='*'.join(f'clip(max(({a}-t)/0.045,(t-{b})/0.045),0,1)' for a,b in quiet)
    chain=("atrim=start=55.96:end=121.08,highpass=f=88,"
           "volume=15dB,acompressor=threshold=0.1:ratio=3:attack=8:release=150:makeup=1.5,"
           "alimiter=limit=0.90:level=0:latency=1,aresample=48000,"
           f"asetnsamples=n=240:p=0,volume='{gain}':eval=frame,"
           "atrim=start=56:end=121,asetpts=PTS-STARTPTS,afade=t=in:d=0.02,afade=t=out:st=64.92:d=0.08")
    run(['-i',sound,'-af',chain,'-ar','48000','-ac','1','-c:a','pcm_s16le','voice.wav'])
def master(side,source):
    # Each camera is decoded in sequence. Fragments never change speed or swap words.
    role=1 if side=='main' else 2
    inputs=[]
    f=[]
    order=[]
    for j,k in enumerate(sorted({s[role] for s in grid})):
        inputs.extend(['-threads','2','-i',raw(k)])
        ix=[i for i,r in enumerate(grid) if r[role]==k]
        x,y,w=crops[k]
        h=round(w*.75/2)*2
        scale=('scale=720:576:flags=lanczos,' if draft else '')
        filter0=(f'[{j}:v]trim=end_frame=3025,setpts=N/(25*TB),{scale}'
                 f'crop={w}:{h}:{x-w//2}:{y-h//2},scale=640:480:flags=lanczos,setsar=1,'
                 'eq=contrast=1.035:gamma=1.18:saturation=1.04,unsharp=5:5:0.32:3:3:0')
        if len(ix)>1: filter0+=f',split={len(ix)}'
        f.append(filter0+''.join(f'[raw{i}]' for i in ix))
        for i in ix:
            a=round(grid[i][0]*25)
            b=round((grid[i+1][0] if i+1<len(grid) else finish)*25)
            f.append(f'[raw{i}]trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS[v{i}]')
    f.append(''.join(f'[v{i}]' for i in range(len(grid)))+f'concat=n={len(grid)}:v=1:a=0,fps=25[out]')
    run([*inputs,'-i',home/'voice.wav','-filter_complex_threads','2','-filter_complex',';'.join(f),
         '-map','[out]','-map',f'{len(inputs)//4}:a',*engine._H264,'-crf','15','-g','50',*engine._AAC,
         '-metadata','artist=AMI Meeting Corpus | ES2002a | CC BY 4.0',
         '-metadata','comment=ReCut edited excerpt, 56-121 s. https://groups.inf.ed.ac.uk/ami/corpus/ | https://creativecommons.org/licenses/by/4.0/',
         '-movflags','+faststart',folder/source])
    media=engine._probe(folder/source)
    print(side,media)
    assert abs(media.duration-length)<.035 and media.audio
sources=[('v1','设计组会 · 主剪','main','raw/main.mp4'),('v2','同期视角 · 备选','alt','raw/alt.mp4')]
def prepare():
    (folder/'raw').mkdir(exist_ok=True,parents=True)
    if (folder/'privacy').exists(): raise ValueError('Existing project. Do not overwrite.')
    for k in camera:check(k)
    audio()
    for _,_,role,source in sources:master(role,source)
def analyze():
    doc=projects.make(pid,'设计组会 · 真人多机位')
    projects.ingest(doc,sources,folder,FaceIndex(folder),progress)
    (folder/'observations.json').write_text(json.dumps(doc,ensure_ascii=False),encoding='utf8')
    report(doc)
def report(doc):
    print(doc['sync_reports'])
    for s in doc['shots']: print(s['id'],s['start'],s['end'],s.get('paired','.'),s['people'])
if __name__=='__main__':
    if 'prepare' in sys.argv:prepare()
    if 'analyze' in sys.argv:analyze()
    if 'report' in sys.argv:report(json.loads((folder/'observations.json').read_text(encoding='utf8')))
