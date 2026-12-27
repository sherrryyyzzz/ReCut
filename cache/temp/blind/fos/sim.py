import numpy as np, pickle,sys
from pathlib import Path
from scripts.score_turns import score
from scripts.dialogue_meeting import read, load, projects,patch
from algorithms.optimization import dialogue,dialogue_pacing as pace
base=Path("cache/temp/blind/fos")
work=Path("cache/temp")
def grab(name,dir,tag):
    folder=work/dir
    ini=base if name=="fos" else folder
    doc=load("seat",folder)
    by={s["id"]:s["start"] for s in doc["shots"]}
    cams={v["id"]:Path(v["source"]).stem for v in doc["videos"]}
    blocked = next(iter(cams.values()))
    projects.PROJECTS=folder.parent
    groups=[]
    choose=dialogue._choose
    def record(beats):
        c=choose(beats)
        groups.append((beats,c))
        return c
    with patch.object(dialogue.dialogue_signal,"extract",return_value=read(ini/"revised.json")), patch.object(dialogue.dialogue_turns,"affinities",return_value=np.load(ini/"affinity.npy")), patch.object(dialogue,"_choose",record):
        _,plan=projects.decisions(doc)
    labels=read(Path("data/output")/tag/"labels.json")
    print(name, [len(b) for b,c in groups], "count",len(plan),cams)
    return groups, by,cams,blocked,labels
if 'grab' in sys.argv:
    trials={k:grab(k,*v) for k,v in dict(fos=('dialogue/meeting','dialogue-stress'),ami=('turns/session','turn-stress'),studio=('turns/studio','turn-stress/studio')).items()}
    pickle.dump(trials,open(base/"groups.pkl","wb"))
trials=pickle.load(open(base/"groups.pkl","rb"))
def run(f=None,show=False):
    for name,(groups,by,cams,blocked,labels) in trials.items():
        timeline=[]
        for beats,cuts in groups:
            c=f(beats,list(cuts)) if f else cuts
            for i,((r,p,a,b,sc,who,v,m),cam) in enumerate(zip(beats,c)):
                t=round(by[r['id']]+a,3)
                end=round(by[r['id']]+b,3)
                assert cam in p 
                timeline.append(dict(start=t,end=end,agent=cams[cam]))
                if show and name=='fos' and i%2==0:
                    print('%4.1f'%t,(cams.get(who) or ('X' if who=="" else '.')),''.join(cams[x] for x in c[i:i+2]),''.join(str(int(y[6]*9+.1)) for y in beats[i:i+2]),' '.join(cams[k]+str(round(10*m[k]))+':'+str(round(sc[k],1)) for k in sorted(m)))
        res=score(labels,dict(blocked=blocked,timeline=timeline))
        print(name, {k:res[k] for k in ['matched_pct','reaction_hits','nod_hits','full_reactions','padded_reactions','cuts','inside_turn','brief_hits','runs_under_2s','longest_s']})
        print(' '.join(str(row["start"])+row["agent"] for i,row in enumerate(timeline) if i==0 or timeline[i-1]['agent']!=row['agent']))
        print(' '.join(str(row["start"])+row["agent"]+('+' if row["with_context"] else '~' if row["complete"] else '-') for row in res["reaction_events"] if row["hit"]))
if "new" in sys.argv:
    from algorithms.optimization.dialogue_reactions import refine
    run(refine,"show" in sys.argv)
else:
    run(None,"show" in sys.argv)
