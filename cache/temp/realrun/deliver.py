import json,shutil,sys,time
from configs import local
from backend import projects,playback
from algorithms.video import engine
from scripts.check_live import EXAMPLE, evaluate
from pathlib import Path

home=local.CACHE/'temp'/'realrun'
folder=local.PROJECTS/EXAMPLE

def prepare(tag):
    d=json.loads((home/tag/'doc.json').read_text(encoding='utf8'))
    obs=d["shots"][0]["observed"]
    d["settings"]["blocked"]=[max(obs,key=lambda i:len(obs[i]))]
    stats=evaluate(d)
    print(tag,stats)
    (home/(tag+'-metrics.json')).write_text(json.dumps(stats,indent=2),encoding='utf8')
    return d
def progress(q,msg):
    if q>=progress.last+.20:
        print(msg,flush=True)
        progress.last=q
progress.last=-1
def save():
    doc=prepare('release')
    doc.update(id=EXAMPLE,name="设计组会 · 自动重剪",example="ami_automatic",
               credit="AMI Meeting Corpus ES2002a · CC BY 4.0 · 56–121 秒，节选改编",
               warning="演示情境 · 预先隐去姓名和目标自述原声。远景待辨时，优先改用同期画面。")
    shots,plan=projects.decisions(doc)
    index={s['id']:s for s in shots}
    print('choices',[(x['id'],x['use']) for x in plan if x["action"]!='keep'])
    print('visible',[(p['id'],p['thumb']) for p in doc['people'] if not p.get('distant') and not p.get('fleeting')])
    assert all(r["action"]!="skip" for r in plan)
    assert not doc['settings']['overrides'] and not doc['settings']['edits']
    if not 'save' in sys.argv:return
    assert not folder.exists()
    (folder/'raw').mkdir(parents=True)
    for k in ('faces','proxy','thumbs'):shutil.copytree(home/'release'/k,folder/k)
    for v,n,title in zip(doc['videos'],('main','alt','speaker'),('组会主剪','同期反应镜头','主持人连续近景')):
        rel='raw/'+n+'.mp4'
        shutil.copyfile(v['source'],folder/rel)
        v.update(name=title,source=rel)
    projects.save(doc,create=True)
    render(doc)
def render(doc):
    clips=projects.clips_for(doc,'follow',False)
    _,video,audio=engine._assemble(clips,home/'draft.mp4')
    print('video blocks',len(video),'audio blocks',len(audio))
    engine.export_video(clips,home/'draft.mp4',progress)
    print(engine._probe(home/'draft.mp4'))
    progress.last=-1
    print(playback.screen(doc,progress))
if __name__=='__main__':
    if 'bench' in sys.argv:
        for name in ('baseline','repeat','release'):
            if (home/name/'doc.json').is_file():prepare(name)
    elif 'render' in sys.argv:render(projects.get(EXAMPLE))
    else:save()
