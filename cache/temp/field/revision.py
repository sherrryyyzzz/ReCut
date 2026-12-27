from cache.temp.field.publish import *
from scripts.check_screening import check
from algorithms.detection.audit_models import AuditModels
from algorithms.video.privacy import _merge,frame_map
import numpy as np
location = base/'repeat'
old=projects.get(EXAMPLE)
def prepare():
    d=json.loads((location/'doc.json').read_text(encoding='utf8'))
    select(d)
    from algorithms.optimization.foreground import suggest
    suggest(d,location)
    print('Repeat run',measure(d,True),flush=True)
    show=[p['id'] for p in d['people'] if not p.get('secondary')]
    print('Featured',show)
    stats=measure(d)
    assert stats['length']==96 and stats['remaining_seconds']==stats['unnecessary_seconds']==0 and stats['matched_cuts']==19
    assert old['rev']==1 and old['example']=='ami_field' and d['settings']==old['settings']
    for key in ['name','example','credit','warning','preview_audio','id','rev']:
        d[key]=old[key]
    d['screen_revision']=old['rev']+1
    # Keep old snapshot media intact until a new validated plan is ready.
    for v,ov in zip(d['videos'],old['videos']):
        assert Path(v['source']).name == Path(ov['source']).name
        v.update(source=ov['source'],name=ov['name'])
    oldshots,oldplan=projects.decisions(old)
    items,newplan=projects.decisions(d)
    def selected(shots,plan):
        index={s['id']:s for s in shots}
        return [index[c['use']] for c in plan]
    a=selected(oldshots,oldplan);b=selected(items,newplan)
    for i,(left,right) in enumerate(zip(a,b)):
        if left['video']!=right['video'] or left['start']!=right['start']:
            print('change',i+1,left['video'],left['start'],right['video'],right['start'])
    print('max grid deviation',max(abs(item['start']-row['start']-{'v1':0,'v2':1.6,'v3':3.2,'v4':.6,'v5':2}[item['video']]) for item,row in zip(b,items)))
    for obj in [*d['videos'],*d['people'],*d['shots'],*(b for s in d['shots'] for b in s.get('bodies',()))]:
        for k in ['proxy','thumb']:
            if not obj.get(k):continue
            src=Path(obj[k])
            # Reuse unchanged thumbnails and avoid partial replacement of open files.
            dst=folder/src
            if k=='proxy' or not dst.is_file() or dst.read_bytes()!=(location/src).read_bytes():
                name=('track_next_' if src.name.startswith('track_') else 'next_')+src.name
                rel=src.with_name(name)
                shutil.copyfile(location/src,folder/rel)
                obj[k]=rel.as_posix()
    print('saving',flush=True)
    projects.save(d)
def finish():
    d=projects.get(EXAMPLE)
    assert d['rev']==2
    clips=projects.clips_for(d,'main')
    nextpath=base/'update.mp4'
    engine.export_video(clips,nextpath,progress)
    print('rendered',flush=True)
    assert (base/'checked.json').exists()
    baseline=base/'initial.mp4'
    if not baseline.exists():shutil.copyfile(SCREEN,baseline)
    shutil.copyfile(nextpath,SCREEN)
    print('updated',flush=True)
def qc():
    d=projects.get(EXAMPLE)
    result=check(d,SCREEN)
    print(result,flush=True)
    (base/'qc.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    assert result['ok']
def changes():
    d=projects.get(EXAMPLE)
    assert d['rev']==2
    shots,plan=projects.decisions(d)
    clips=projects.clips_for(d,'main')
    spans=frame_map(plan,clips)
    refer=cv2.VideoCapture(str(base/'initial.mp4'))
    latest=cv2.VideoCapture(str(SCREEN))
    i=frames=current=0
    events=[]
    active={}
    models=AuditModels(d,folder)
    while True:
        ok,r=refer.read()
        yes,f=latest.read()
        assert ok==yes
        if not ok:break
        while current+1<len(spans) and i>=spans[current]['end']:
            current+=1;active.clear()
        if not np.array_equal(r,f):
            _merge(events,active,models.scan(f),spans[current],i,d['settings']['blocked'])
            frames+=1
        i+=1
    assert i==2880
    refer.release();latest.release()
    result=dict(changed=frames,unchanged=i-frames,alarms=events,warnings=models.warnings,coverage=models.coverage)
    print(result,flush=True)
    (base/'changes.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':
    for command in sys.argv[1:]:
        {'save':prepare,'render':finish,'qc':qc,'changes':changes}[command]()
