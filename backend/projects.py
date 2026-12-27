"""Local project snapshots and export decisions. Raw findings are immutable."""
from configs.local import DATA, PROJECTS, SAMPLES
from pathlib import Path
import copy
import json
import time
import sqlite3
import re
from contextlib import closing
import cv2
import numpy as np
from algorithms.optimization.plan import build_plan, can_mask_alternate
from algorithms.optimization import mosaic
from backend.identities import resolve,flag_distant_groups
from algorithms.optimization.continuity import analyze_continuity
from algorithms.video.engine import boundary_rgb,analyze
from algorithms.optimization.multicam import find_windows,apply_pairs

DB=DATA/"recut.sqlite3"

def setup_db():
    with closing(sqlite3.connect(DB)) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS projects(
          id TEXT PRIMARY KEY, name TEXT NOT NULL, stamp REAL, rev INTEGER, doc TEXT)""")
        db.commit()

def ls():
    with closing(sqlite3.connect(DB)) as db:
        return [dict(id=x,name=y,stamp=z) for x,y,z in db.execute(
            "SELECT id,name,stamp FROM projects ORDER BY stamp DESC")]

def get(pid):
    with closing(sqlite3.connect(DB)) as db:
        row=db.execute("SELECT doc FROM projects WHERE id=?",(pid,)).fetchone()
    if not row: raise KeyError("找不到工程")
    return json.loads(row[0])

def save(doc,create=False):
    version=doc.get("rev",0)
    doc["rev"]=version+1
    with closing(sqlite3.connect(DB)) as db:
        payload=(doc["name"],time.time(),doc["rev"],json.dumps(doc,ensure_ascii=False),doc["id"])
        if create:
            db.execute("INSERT INTO projects (name,stamp,rev,doc,id) VALUES(?,?,?,?,?)",payload)
        else:
            cur=db.execute("UPDATE projects SET name=?,stamp=?,rev=?,doc=? WHERE id=? AND rev=?",payload+(version,))
            if cur.rowcount!=1:
                raise ValueError("工程已在其他窗口更改，请重新打开工程")
        db.commit()

def make(pid,title):
    return dict(id=pid, name=title,people=[],videos=[],shots=[],warning="",rev=0,
                settings={"blocked":[],"mosaic":[],"mosaic_styles":{},"overrides":{},"edits":{},"labels":{},"clues":{},"keywords":[]})

def add_video(doc,meta,vid,role,name,source):
    for shot in meta.pop("shots"):
        shot.update(event=shot.get("event",""),role=role,exclude=False)
        doc["shots"].append(shot)
    doc["videos"].append(dict(id=vid,name=name,role=role,source=source,**meta))

def ingest(doc, sources, folder, faces, progress, *, bodies=None):
    """Analyze main cameras first. Keep their time signatures only until import ends."""
    from algorithms.detection.faces import FaceIndex
    if isinstance(faces, FaceIndex):
        faces.single_source = len(sources) == 1 and not doc["videos"]
    use_sync=any(role=="alt" for _,_,role,_ in sources)
    primary={}
    doc["sync_reports"]=[]
    for i,(vid,name,role,source) in enumerate(sources):
        def report(f,msg):
            progress((i+f)/len(sources),f"{i+1}/{len(sources)} · {msg}")
        def match(signals,duration):
            windows,reports=find_windows(doc["shots"],primary,signals,duration,vid)
            doc["sync_reports"].extend(reports)
            return windows
        signals={} if use_sync else None
        meta=analyze(folder/source,folder,vid,faces,report,signals=signals,bodies=bodies,
                     match=match if role=="alt" else None)
        if role=="main" and use_sync: primary[vid]=signals
        add_video(doc,meta,vid,role,name,source)
    apply_pairs(doc["shots"])
    if faces is not None:
        doc["people"]=faces.people()
        from algorithms.detection.portrait_links import repair_portraits
        repair_portraits(doc,folder,bodies)
    if bodies is not None:
        progress(.998, "核对跨机位人物轨迹")
        bodies.finish(doc)
    if faces is not None:
        flag_distant_groups(doc,getattr(faces,"weak_ids",set()))
        from algorithms.detection.return_views import flag_return_views
        from algorithms.optimization.reactions import signal
        flag_return_views(doc,folder)
        from algorithms.optimization.foreground import suggest
        suggest(doc,folder)
        for shot in doc["shots"]:
            cues = signal(shot)
            if cues:
                shot["reaction"] = cues
        if bodies is not None:
            from algorithms.detection import contact, motion_heads, return_tracks, scene_heads
            motion_heads.prepare(doc,folder,progress)
            return_tracks.prepare(doc,folder,progress)
            scene_heads.prepare(doc,folder,progress)
            contact.prepare(doc,folder,progress)
    for row in doc["sync_reports"]:
        origins={s["id"] for s in doc["shots"] if s["video"]==row["main"]}
        row["matched"]=sum(s.get("paired") in origins for s in doc["shots"] if s["video"]==row["alt"])

def _prepare(doc):
    state=doc["settings"]
    shots=copy.deepcopy(doc["shots"])
    persons={p["id"] for p in doc["people"]}
    persons.update(k for k in state["labels"] if re.fullmatch(r"m[0-9]{1,16}",k))
    if not set(state["blocked"])<=persons:
        raise ValueError("人物编号无效")
    from algorithms.video.clues import validate_clues
    validate_clues(doc,persons)
    resolve(shots, state, persons)
    masks = mosaic.prepare(doc, shots, PROJECTS/doc["id"])
    if state["blocked"] and not state.get("mosaic"):
        from algorithms.optimization import avoidance
        avoidance.prepare(doc, shots, PROJECTS/doc["id"])
    return shots,masks

def decisions(doc):
    state=doc["settings"]
    shots,masks=_prepare(doc)
    plan = build_plan(shots,state["blocked"],state["overrides"],mosaics=masks,
                      saved_overrides=doc.get("_saved_overrides",state["overrides"]))
    if len(state["blocked"]) == 1 and not state.get("mosaic"):
        from algorithms.optimization import speech_cuts, dialogue
        speech_cuts.refine(doc, shots, plan, PROJECTS/doc["id"])
        speech_cuts.advance(doc, shots, plan, PROJECTS/doc["id"])
        dialogue.direct(doc, shots, plan, PROJECTS/doc["id"])
    if set(state["blocked"])-set(state.get("mosaic",())) and not state.get("disable_foreground"):
        from algorithms.optimization.foreground import frame_choices
        frame_choices(shots,plan)
    return shots,plan

def public(doc):
    shots,plan=decisions(doc)
    report=analyze_continuity(shots,plan)
    for s in shots:
        for body in s.get("bodies",[]):
            body.pop("path",None)
        s["has_positions"]=bool(s.get("tracks"))
        s["uncertain"]=list(s.get("incomplete",{}))
        for key in ("feature","tracks","head","tail","observed","incomplete","support","motion_masks","return_masks"):
            s.pop(key,None)
    people=doc["people"]+[dict(id=k,name=v,thumb=None) for k,v in doc["settings"]["labels"].items()
                           if re.fullmatch(r"m[0-9]{1,16}",k)]
    result={**doc,"shots":shots,"plan":plan,"people":people,"continuity":report,
            "videos":[{k:v for k,v in x.items() if k!="source"} for x in doc["videos"]]}
    result.pop("_saved_overrides",None)
    return result

def mask_samples(doc, pid):
    """Return this person's original paths, preserving other people's edits."""
    state=copy.deepcopy(doc["settings"])
    if pid not in state["blocked"]:
        state["blocked"].append(pid)
    activating = pid not in state.get("mosaic",[])
    if activating:
        state.setdefault("mosaic",[]).append(pid)
    style=state.get("mosaic_styles",{}).pop(pid,None)
    sample_doc=dict(doc,settings=state,_mask_seed_styles=doc["settings"].get("mosaic_styles",{}))
    if activating and state["overrides"]:
        # The picker must show the same camera as Apply. Keep a pinned
        # alternate when the original still cannot appear in the cut.
        shots, masks = _prepare(sample_doc)
        by_id = {s["id"]:s for s in shots}
        blocked = set(state["blocked"])
        for sid, use in list(state["overrides"].items()):
            src = by_id[sid]
            owners = mosaic.targets(src, blocked)
            if not src.get("exclude") and pid in owners and owners.issubset(state["mosaic"]):
                del state["overrides"][sid]
            elif use in by_id:
                alt = by_id[use]
                required = mosaic.targets(alt, blocked)
                if required and not can_mask_alternate(alt, masks.get(use), required):
                    del state["overrides"][sid]
    # A saved selection can repair a missing part of an alternate's path.
    # Choose cameras with all corrections intact, then return the base paths
    # for the editor. Stripping a retrack before matching could drop a pin.
    if style and any(s["role"]=="alt" and s["id"] in spec.get("retracks",{})
                     for spec in doc["settings"]["mosaic_styles"].values() for s in doc["shots"]):
        _,plan=decisions(doc)
        _,base=_prepare(sample_doc)
    else:
        _,plan=decisions(sample_doc)
        base={}
    fields=("mosaic","mosaic_people","mosaic_owners","mosaic_keys","mosaic_widths",
            "mosaic_base_widths","mosaic_retracked","mosaic_review","mosaic_full","mosaic_partial",
            "mosaic_absent","mosaic_resumed","mosaic_links","mosaic_replacement")
    samples=[]
    for choice in plan:
        if not choice["use"] or pid not in choice.get("mosaic_owners",()):
            continue
        sid=choice["use"]
        source=base.get(sid,choice)
        sample={k:source[k] for k in fields if k in source}
        sample["id"]=sid
        if sid!=choice["id"]:
            sample.update(origin=choice["id"],mosaic_replacement=True)
        samples.append(sample)
    return samples


def render_styles(doc):
    """Only the server may map public style IDs to a project-local PNG path."""
    from backend.mask_assets import image_path
    result={}
    for key,spec in doc["settings"].get("mosaic_styles",{}).items():
        name=spec.get("style","pixel")
        if name in mosaic.FILTERS:
            entry={"kind":name}
            if name!="black" and spec.get("strength",100)!=100:
                entry["strength"]=spec["strength"]
        else:
            entry={"kind":"image","path":str(image_path(doc["id"],name))}
        result[key]=entry
    return result


def clips_for(doc,audio_mode="follow",align=False):
    """Build independent picture and sound ranges from a freshly validated plan."""
    if audio_mode not in {"follow","mute","main"}:
        raise ValueError("未知的声音模式")
    shots,plan=decisions(doc)
    index={s['id']:s for s in shots}
    sources={v['id']:PROJECTS/doc['id']/v['source'] for v in doc['videos']}
    blocked=set(doc["settings"]["blocked"])
    selected=set(doc["settings"].get("mosaic", ()))
    styles=render_styles(doc) if doc["settings"].get("mosaic_styles") else {}
    clips=[]
    from algorithms.optimization.dialogue import expand
    plan = list(expand(plan))
    used={}
    for pos,choice in enumerate(plan):
        if not choice["use"]:continue
        s=index[choice["use"]]
        original=index[choice["id"]]
        replacement=choice["id"]!=s["id"]
        piece = choice.get("piece")
        if piece:
            span_length = original["end"]-original["start"]
            if (selected or choice["id"] in doc["settings"]["overrides"] or not replacement
                    or s.get("paired") != original["id"] or s.get("mute") or original.get("mute")
                    or s.get("auto_event") != original.get("auto_event")
                    or not 0<=piece["start"]<piece["end"]<=s["end"]-s["start"]+.00001
                    or abs(choice["angles"][-1]["end"]-span_length)>.00001):
                raise ValueError("同期机位片段越界或选择已变更")
        # A take may recur within the same event, but the selected source
        # intervals must be disjoint and must never be reused in other events.
        earlier = used.get(s["id"])
        if ((earlier and (not piece or earlier[0]!=choice["id"] or earlier[1]>piece["start"]))
                or original["role"]!="main" or
                (replacement and (s["role"]!="alt" or not s["event"].strip() or
                                  s["event"].strip()!=original["event"].strip()))):
            raise ValueError("复核未通过，备用镜头重复或事件不匹配")
        used[s["id"]]=(choice["id"],piece["end"] if piece else float("inf"))
        crop=choice.get("crop")
        cropping=(choice["action"]=="crop" and choice["id"]==s["id"] and crop
                  and doc["settings"]["overrides"].get(s["id"])=="crop")
        required=mosaic.targets(s,blocked)
        masking=(choice["action"]=="mosaic" and not crop
                 and bool(choice.get("mosaic")) and bool(required) and required<=selected
                 and required==set(choice.get("mosaic_people", ()))
                 and bool(choice.get("mosaic_replacement"))==replacement
                 and (not replacement or can_mask_alternate(s, choice, required)))
        if (s["exclude"] or ((choice["action"]=="mosaic" or choice.get("mosaic_replacement")) and not masking)
                or (not masking and (s.get("guard") or s.get("hold") or (required and not cropping)))):
            raise ValueError("复核未通过，仍有受限制镜头")
        lead = choice.get("lead_in",0.)
        tail = plan[pos+1].get("lead_in",0.) if pos+1<len(plan) else 0.
        def span(shot):
            if piece:
                return dict(source=str(sources[shot["video"]]),start=round(shot["start"]+piece["start"],6),
                            end=round(shot["start"]+piece["end"],6))
            return dict(source=str(sources[shot['video']]),
                        start=round(shot['start']-lead,6) if lead else shot['start'],
                        end=round(shot['end']-tail,6) if tail else shot['end'])
        clip=span(s)
        if masking:
            # The planner already applied size and position corrections in
            # shot-relative time. Preserve those keys for both video outputs.
            clip["mosaic"]=choice["mosaic"]
            for field in ("mosaic_widths","mosaic_absent"):
                if field in choice:
                    clip[field]=choice[field]
            owners=choice.get("mosaic_owners",())
            if (len(owners)!=len(clip["mosaic"]) or not set(owners)<=required
                    or (not choice.get("mosaic_full") and set(owners)!=required)):
                raise ValueError("打码轨迹与人物不匹配，请重新预览")
            presets=[styles.get(owner,{"kind":"pixel"}) for owner in owners]
            if any(s!={"kind":"pixel"} for s in presets):
                clip["mosaic_styles"]=presets
        if cropping or (crop and crop.get("foreground")):
            clip["crop"]=crop
        if align or audio_mode=="main":
            clip["duration"]=(piece["end"]-piece["start"] if piece else original["end"]-original["start"]+lead-tail)
        if audio_mode=="main":
            clip["audio"]=span(original) if not original["exclude"] else None
        if audio_mode=="mute" or original.get("mute") or (audio_mode=="follow" and s.get("mute")):
            clip["audio"]=None
        clips.append(clip)
    if not clips:raise ValueError("没有可导出的镜头，请调整限制或标记同一事件的备用素材")
    return clips

def demo():
    """Build a separate project from explicitly labelled original illustrations."""
    _example("demo","落日球场","labels.json","main")
    _example("edge","场边运球","edge.json","edge")
    _paired_demo()


def _paired_demo():
    """The automatic matcher sees two videos, without event labels or a clock offset."""
    import math
    import shutil
    if not (SAMPLES/"multicam.mp4").exists():return
    try:get("sync");return
    except KeyError:pass
    doc=make("sync","双机位球场")
    folder=PROJECTS/"sync"
    (folder/"faces").mkdir(exist_ok=True,parents=True)
    sources=[("v1","A 机 · 全景","main",str(SAMPLES/"main.mp4")),
             ("v2","B 机 · 局部视角","alt",str(SAMPLES/"multicam.mp4"))]
    ingest(doc,sources,folder,None,lambda *args:None)
    # Only the illustrated players are annotated. Apply these *after* matching.
    labels=json.loads((SAMPLES/"labels.json").read_text(encoding="utf8"))
    for person in labels["people"]:
        filename=person["thumb"]
        shutil.copyfile(SAMPLES/filename,folder/"faces"/filename)
        doc["people"].append({**person,"thumb":"faces/"+filename})
    for s in doc["shots"]:
        s.pop("tracking",None)
        if s["role"]=="alt":
            for a,b,pid in [(4.25,7.25,"p2"),(7.25,10.25,"p3"),(16.25,19.25,"p3")]:
                if min(s["end"],b)-max(s["start"],a)>.005:s["people"].append(pid)
            continue
        # Coordinates are derived from the animation, never passed as model predictions.
        n=round((s["start"]+s["end"])*12)
        which=min(5,n//72)
        s["people"]=labels["main"][which]["people"][:]
        if not s["people"]:continue
        pid=s["people"][0]
        pts=[]
        for i in range(0,round((s["end"]-s["start"])*24),2):
            u=(s["start"]+i/24-3*which)/3
            x,y,k,sx,sy={
                0:(343+20*u,239+5*math.sin(u*2*math.pi),1.92,719,315),
                1:(804-24*u,193+5*math.sin(u*3*math.pi),2.05,331,316),
                2:(291+36*u,338+6*math.cos(u*2*math.pi),1.5,380,426),
                3:(319+45*u,338-67*math.sin(u*math.pi),1.7,828,333),
                5:(823,277+15*math.cos(u*math.pi*3),1.85,959,301)
            }[which]
            z=1+.035*(u if which%2==0 else 1-u)
            x,y,k=sx+(x-sx)*z,sy+(y-sy)*z,k*z
            pts.append([round(i/24,5),round((x-k*60)/1280,5),round(max(0,y-k*70)/720,5),
                        round(120*k/1280,5),round(130*k/720,5)])
        s["tracks"]={pid:pts}
    doc["settings"]["blocked"]=["p1"]
    decisions(doc)
    save(doc,create=True)


def _example(pid,title,manifest,main_file):
    import shutil
    info=SAMPLES/manifest
    if not info.exists():return
    try:get(pid);return
    except KeyError:pass
    labels=json.loads(info.read_text(encoding="utf-8-sig"))
    doc=make(pid,title)
    folder=PROJECTS/pid
    for sub in ["proxy","thumbs","faces"]:(folder/sub).mkdir(parents=True,exist_ok=True)
    for p in labels["people"]:
        name=p["thumb"]
        shutil.copyfile(SAMPLES/name,folder/"faces"/Path(name).name)
        doc["people"].append({**p,"thumb":"faces/"+Path(name).name})
    for role,name in [("main",title+" · 主片"),("alt","场边视角 · 备用")]:
        source="proxy/"+role+".mp4"
        shutil.copyfile(SAMPLES/((main_file if role=="main" else role)+".mp4"),folder/source)
        cap=cv2.VideoCapture(str(folder/source))
        data=dict(proxy=source,audio=False,width=int(cap.get(3)),height=int(cap.get(4)),
                  duration=labels[role][-1]["end"],shots=[])
        try:
            for i,s in enumerate(labels[role]):
                sid=f"{role}_{i+1}"
                cap.set(cv2.CAP_PROP_POS_MSEC,(s["start"]+s["end"])*500)
                ok,frame=cap.read()
                if not ok:raise ValueError("示例画面读取失败")
                thumb=f"thumbs/{sid}.jpg"
                cv2.imencode(".jpg",cv2.resize(frame,(352,198)))[1].tofile(str(folder/thumb))
                h=cv2.calcHist([frame],[0,1,2],None,[5,5,5],[0,256]*3)
                for key,t in (("head",s["start"]),("tail",s["end"]-1/24)):
                    cap.set(cv2.CAP_PROP_POS_FRAMES,round(t*24))
                    ok,boundary=cap.read()
                    if ok:s[key]=boundary_rgb(boundary)
                data["shots"].append(dict(s,id=sid,video=role,thumb=thumb,feature=np.sqrt(h.ravel()).tolist()))
        finally:cap.release()
        add_video(doc,data,role,role,name,source)
    doc["settings"]["blocked"]=["p1"]
    if pid=="edge":
        doc["settings"]["overrides"]={"main_1":"crop"}
    decisions(doc)
    save(doc,create=True)
