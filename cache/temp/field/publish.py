from configs import local
from backend import projects,playback
from algorithms.video import engine
from algorithms.video.privacy import inspect_video
from algorithms.detection.return_views import flag_return_views
from backend.identities import flag_distant_groups
from algorithms.optimization.reactions import signal
from scripts.check_field import measure,select,EXAMPLE,SCREEN
from pathlib import Path
import sys,json,cv2,shutil
cv2.setNumThreads(2)
base=local.CACHE/'temp'/'field'
folder=local.PROJECTS/EXAMPLE
src=base/'after'
def progress(q,msg):
    if q>=progress.f+.1 or q==1:
        print(q,msg,flush=True)
        progress.f=q
progress.f=-1
def refresh():
    doc=json.loads((src/'doc.json').read_text(encoding='utf8'))
    flag_distant_groups(doc,set())
    flag_return_views(doc,src)
    for s in doc['shots']:
        if s.get('view',{}).get('mouth') and s['view']['mouth']['pairs']<12:s['view']['mouth']=None
        cue=signal(s)
        if cue:s['reaction']=cue
    person=select(doc)
    print('primary',[(p['id'],p['thumb']) for p in doc['people'] if not p.get('secondary')],flush=True)
    (src/'post.json').write_text(json.dumps(doc,ensure_ascii=False),encoding='utf8')
    print(measure(doc,True),flush=True)
    return doc
def save():
    doc=json.loads((src/'post.json').read_text(encoding='utf8'))
    stats=measure(doc)
    assert stats['missed_main_seconds']==stats['remaining_seconds']==stats['unnecessary_seconds']==0,stats
    assert stats['length']==96 and not stats['omitted_seconds']
    assert not folder.exists()
    doc.update(id=EXAMPLE,name='研究组开会 · 四人实拍',example='ami_field',preview_audio='main',
        credit='AMI Meeting Corpus IN1002 · CC BY 4.0 · 4–100 秒，节选改编',
        warning='演示设定 · 米色衬衫成员仅退出画面。保留现场原声。主片人物优先显示，其他候选可展开核对。')
    (folder/'raw').mkdir(parents=True)
    for k in ('faces','proxy','thumbs'):shutil.copytree(src/k,folder/k)
    for v,title in zip(doc['videos'],['组会主剪','靠墙双人机位','蓝衬衫近景','深色上衣近景','书架旁双人机位']):
        original=Path(v['source'])
        fn='raw/'+original.name
        shutil.copyfile(original,folder/fn)
        v.update(name=title,source=fn)
    projects.save(doc,create=True)
def render():
    d=projects.get(EXAMPLE)
    clips=projects.clips_for(d,"main")
    print('blocks',list(map(len,engine._assemble(clips,SCREEN)[1:])),flush=True)
    engine.export_video(clips,SCREEN,progress)
    print(engine._probe(SCREEN),flush=True)
def audit():
    d=projects.get(EXAMPLE)
    clips=projects.clips_for(d,"main")
    result=inspect_video(SCREEN,d,folder,projects.decisions(d)[1],clips,progress)
    print({k:v for k,v in result.items() if k!='events'},len(result['events']),flush=True)
    (base/'checked.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':
    for arg in sys.argv[1:]:
        progress.f=-1
        if arg=='preview': print(playback.screen(projects.get(EXAMPLE),progress))
        else:globals()[arg]()
