"""Confirm the camera log against detector tracks, then let ReCut plan the edit."""
from cache.temp.livecut.stage import *
from algorithms.optimization.multicam import find_windows, apply_pairs
from algorithms.video.audio_sync import audio_signature
from collections import defaultdict,Counter
import shutil
who={'C':'p1','D':'p2','B':'p8','A':'p9'}
def shots_for(video,windows):
    items=engine._scan(folder/video['proxy'],folder,video['id'],None,lambda *args:None,windows=windows)
    assert len(items)==len(grid)
    # The container has 65 seconds of audio. On export the final image is held to this end.
    assert 64.95<=items[-1]['end']<=65
    items[-1]['end']=65.
    for i,s in enumerate(items):
        assert abs(s['start']-(grid[i][0]-56))<.001
        s.update(role=video['role'],exclude=False,event=grid[i][3])
        if video['role']=='main':
            s.pop('paired',None)
            s.pop('sync',None)
            s['cut']='start' if i==0 else 'hard'
    return items
def build():
    original=json.loads((folder/'observations.json').read_text(encoding='utf8'))
    v1,v2=original['videos']
    doc=projects.make(pid,original['name'])
    assert not (folder/'privacy').exists()
    for v in v1,v2:v['duration']=65.
    doc['videos']=[v1,v2]
    # Use the edit decision list of the real primary programme for precise boundaries.
    windows=[dict(start=r[0]-56,end=(grid[i+1][0] if i+1<len(grid) else finish)-56,
                  origin=f'cut{i+1}',sync={}) for i,r in enumerate(grid)]
    main=shots_for(v1,windows)
    a,b=[dict(audio=audio_signature(folder/v['proxy'])) for v in (v1,v2)]
    paired,doc['sync_reports']=find_windows(main,{'v1':a},b,65.,'v2')
    print('synchronization',doc['sync_reports'])
    assert len(paired)==15 and all(w['sync']['offset']==0 for w in paired)
    alt=shots_for(v2,paired)
    doc['shots']=main+alt
    apply_pairs(doc['shots'])
    for j,items in enumerate((main,alt),1):
        for i,s in enumerate(items):
            cam=grid[i][j]
            allowed=list(who) if cam=='W' else [cam]
            # Preserve the original detector points. Consolidate split close-up IDs from
            # each verified single-person camera. Do not infer a box on a hidden face.
            if cam!='W':
                key=who[cam]
                points={}
                direct=set()
                for old in original['shots']:
                    if old['video']!=s['video']: continue
                    for cluster,path in old['tracks'].items():
                        seen=old['observed'].get(cluster,[])
                        for t,x,y,w,h in path:
                            now=round(old['start']+t,6)
                            if s['start']<=now<s['end'] and min(w,h)>.105:
                                local=round(now-s['start'],6)
                                if local not in points or w*h>points[local][3]*points[local][4]:
                                    points[local]=[local,x,y,w,h]
                                if t in seen:direct.add(local)
                times=sorted(points)
                if points:
                    s['tracks'][key]=[points[t] for t in times]
                    s['observed'][key]=sorted(direct)
                    group=[]
                    for t in times:
                        if not group or t-group[-1][1]>.15001:group.append([t,t])
                        else:group[-1][1]=t
                    s['support'][key]=[[start,min(end+.04,s['end']-s['start'])] for start,end in group]
                    s['incomplete'][key]=True
            s['people']=[who[k] for k in allowed]
            s.pop('tracking',None)
    # Select representative near-frontal thumbnails, using the project's own face detector.
    portraits=home/'portraits'
    portraits.mkdir(exist_ok=True)
    cap=cv2.VideoCapture(str(folder/v1['source']))
    for k,t in [('C',5.6),('B',18.4),('A',21.8),('D',26.6)]:
        dest=portraits/k
        face=FaceIndex(dest)
        cap.set(cv2.CAP_PROP_POS_FRAMES,round(t*25))
        ok,frame=cap.read()
        assert ok
        got=face.add(frame,t)
        assert len(got)==1,(k,got)
        path='faces/cast_'+k+'.jpg'
        shutil.copyfile(dest/face.people()[0]['thumb'],folder/path)
        doc['people'].append(dict(id=who[k],name=names[k],thumb=path))
    cap.release()
    doc['settings']['blocked']=[who['C']]
    doc['warning']='情境演示 · 已核对人物与切点。姓名及界面设计师的自述已按时间码静音。'
    doc['example']='ami_es2002a'
    doc['credit']='AMI Meeting Corpus · ES2002a · CC BY 4.0 · 摘录重剪'
    _,plan=projects.decisions(doc)
    print([s['action'] for s in plan])
    assert [s['action'] for s in plan]==['replace' if r[1] in ('W','C') else 'keep' for r in grid]
    assert not any(s['action']=='skip' for s in plan)
    (home/'ready.json').write_text(json.dumps(doc,ensure_ascii=False),encoding='utf8')
    if 'save' in sys.argv:projects.save(doc,create=True)
def process():
    doc=projects.get(pid)
    alert=privacy.render(doc,'main',True,True,None,False,[],progress)
    print(alert['url'])
    audit=alert['audit']
    print({k:audit[k] for k in ['status','frames','checked','coverage','warnings']},len(audit['events']))
if __name__=='__main__':
    if 'build' in sys.argv:build()
    if 'render' in sys.argv:process()
