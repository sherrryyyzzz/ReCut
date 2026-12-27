"""ReCut loopback-only service. A single worker avoids simultaneous video decoders."""
from configs.local import ROOT, PROJECTS, OUT, PORT
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from uuid import uuid4
from typing import Annotated, Literal
import logging, re, shutil
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ConfigDict, FiniteFloat
import cv2
from backend import projects
from backend import privacy

app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
jobs={}
pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="recut")
lock=Lock()
cv2.setNumThreads(2)
logger=logging.getLogger("recut")
projects.setup_db()
try:projects.demo()
except Exception:logger.exception("Failed to prepare example project")

@app.middleware("http")
async def local(request:Request,call_next):
    host=request.headers.get("host","")
    if host not in {f"localhost:{PORT}",f"127.0.0.1:{PORT}"}:
        return JSONResponse({"detail":"仅支持本机访问"},status_code=403)
    if request.method not in {"GET","HEAD"}:
        if request.headers.get("origin",f"http://{host}")!=f"http://{host}" or request.headers.get("x-recut")!="1":
            return JSONResponse({"detail":"请使用本机工作台操作"},status_code=403)
        if int(request.headers.get("content-length","0"))>2*1024**3:
            return JSONResponse({"detail":"一次导入请控制在 2 GB 内"},status_code=413)
    result=await call_next(request)
    result.headers["Cache-Control"]="no-store"
    result.headers["X-Content-Type-Options"]="nosniff"
    result.headers["X-Frame-Options"]="DENY"
    result.headers["Content-Security-Policy"]="default-src 'self'; script-src 'self' 'unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'"
    return result

@app.exception_handler(ValueError)
async def invalid(request,ex):return JSONResponse({"detail":str(ex)},status_code=400)

def require(pid):
    try:return projects.get(pid)
    except KeyError:raise HTTPException(404,"工程不存在")

def enqueue(fn):
    jid=uuid4().hex
    def progress(f,msg):
        jobs[jid]=dict(state="busy",fraction=min(1,max(0,f)),message=msg)
    def work():
        try:
            result=fn(progress)
            jobs[jid]={"state":"done","fraction":1,"message":"完成",**result}
        except Exception as e:
            logger.exception("Video job failed")
            jobs[jid]={"state":"error","message":str(e)[:250] or "处理失败，详情见日志"}
    with lock:
        if len(jobs)>100:
            for key in list(jobs):
                if jobs[key]["state"]!="busy":jobs.pop(key)
        progress(0,"等待处理")
        pool.submit(work)
    return {"job":jid}

@app.get("/api/jobs/{jid}")
def status(jid):
    if jid not in jobs:raise HTTPException(404,"任务不存在，请检查最近工程")
    return jobs[jid]

@app.get("/api/projects")
def all_projects():return projects.ls()

@app.get("/api/projects/{pid}")
def open_project(pid:str):return projects.public(require(pid))

@app.get("/api/projects/{pid}/shots/{sid}/positions")
def positions(pid:str,sid:str):
    doc=require(pid)
    shot=next((s for s in doc["shots"] if s["id"]==sid),None)
    if shot is None:raise HTTPException(404,"镜头不存在")
    # Raw detector output is available only on explicit review of this shot.
    from backend.identities import positions as raw_positions
    return raw_positions(shot)

class Edit(BaseModel):
    model_config=ConfigDict(extra="forbid")
    event:str|None=Field(default=None,max_length=60)
    exclude:bool|None=None
    mute:bool|None=None
    people:list[str]|None=None
    cleared:list[str]|None=None

class VoiceSample(BaseModel):
    model_config=ConfigDict(extra="forbid")
    video:str=Field(min_length=1,max_length=64)
    start:FiniteFloat=Field(ge=0)
    end:FiniteFloat=Field(gt=0)


class Clues(BaseModel):
    model_config=ConfigDict(extra="forbid")
    samples:list[VoiceSample]=Field(default_factory=list,max_length=5)
    words:list[str]=Field(default_factory=list,max_length=24)


MaskPathKey = Annotated[str, Field(pattern=r"^[0-9a-f]{16}$")]
MaskPoint = Annotated[list[FiniteFloat], Field(min_length=3, max_length=3)]
MaskPoints = Annotated[list[MaskPoint], Field(min_length=1, max_length=128)]
MaskTracks = Annotated[dict[MaskPathKey, MaskPoints], Field(max_length=64)]
MaskRow = Annotated[list[FiniteFloat], Field(min_length=5, max_length=5)]
MaskInterval = Annotated[list[FiniteFloat], Field(min_length=2, max_length=2)]


class MaskSegment(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    start:FiniteFloat
    path:list[MaskRow]=Field(min_length=1, max_length=30000)
    lost:FiniteFloat|None=None
    absent:list[MaskInterval]=Field(default_factory=list, max_length=30000)
    resumed:list[FiniteFloat]=Field(default_factory=list, max_length=30000)
    size:int=Field(default=100, ge=75, le=180)
    points:list[MaskPoint]=Field(default_factory=list, max_length=128)


MaskSegments = Annotated[list[MaskSegment], Field(min_length=1, max_length=32)]
MaskRetracks = Annotated[dict[MaskPathKey, MaskSegments], Field(max_length=64)]


class MaskStyle(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    style:str=Field(default="pixel",max_length=38)
    size:int=Field(default=100,ge=75,le=180)
    strength:int=Field(default=100,ge=60,le=200)
    sizes:dict[str,int]=Field(default_factory=dict)
    offsets:dict[str,MaskTracks]=Field(default_factory=dict)
    retracks:dict[str,MaskRetracks]=Field(default_factory=dict)


class Settings(BaseModel):
    rev:int
    blocked:list[str]
    mosaic:list[str]=Field(default_factory=list)
    mosaic_styles:dict[str,MaskStyle]=Field(default_factory=dict)
    overrides:dict[str,str]
    edits:dict[str,Edit]
    labels:dict[str,str]
    bindings:dict[str,str]=Field(default_factory=dict)
    dismissed:dict[str,list[str]]=Field(default_factory=dict)
    clues:dict[str,Clues]=Field(default_factory=dict)
    keywords:list[str]=Field(default_factory=list,max_length=40)
    disable_foreground:bool=False

@app.post("/api/projects/{pid}/plan")
def change(pid:str,state:Settings):
    doc=require(pid)
    if state.rev!=doc["rev"]:raise ValueError("此工程已在其他窗口更改，请重新打开")
    if not set(state.edits)<={s["id"] for s in doc["shots"]}:raise ValueError("镜头编号无效")
    if any(len(x)>30 for x in state.labels.values()):raise ValueError("人物名称过长")
    settings=state.model_dump(exclude={"rev"},exclude_none=True)
    # Keep privacy inputs when a previous client only edits shot assignments.
    for key in ("clues","keywords"):
        if key not in state.model_fields_set and key in doc["settings"]:
            settings[key]=doc["settings"][key]
    if "mosaic" not in state.model_fields_set:
        settings["mosaic"]=[p for p in doc["settings"].get("mosaic",[]) if p in state.blocked]
    if "mosaic_styles" not in state.model_fields_set:
        settings["mosaic_styles"]={k:v for k,v in doc["settings"].get("mosaic_styles",{}).items()
                                   if k in settings["mosaic"]}
    # A submitted style replaces the previous one, including an undo to the
    # unedited trajectory. Keep the wire format of old, unadjusted styles.
    for spec in settings["mosaic_styles"].values():
        if not spec.get("offsets"):
            spec.pop("offsets",None)
        if not spec.get("retracks"):
            spec.pop("retracks",None)
        # A null loss time means tracking continued through the shot.
        for tracks in spec.get("retracks",{}).values():
            for segments in tracks.values():
                for segment in segments:
                    segment.setdefault("lost",None)
                    for field in ("absent","resumed"):
                        if not segment.get(field):
                            segment.pop(field,None)
    saved_pins = doc["settings"]["overrides"]
    doc["settings"]=settings
    result=projects.public(dict(doc, _saved_overrides=saved_pins))
    if settings["mosaic_styles"]:
        projects.render_styles(doc)
    projects.save(doc)
    result["rev"]=doc["rev"]
    return result


@app.get("/api/projects/{pid}/mask-samples/{person}")
def mask_samples(pid:str,person:str):
    from backend.mask_assets import recent
    doc=require(pid)
    return dict(rev=doc["rev"],samples=projects.mask_samples(doc,person),images=recent(pid))


class MaskRetrack(BaseModel):
    model_config=ConfigDict(extra="forbid",strict=True)
    rev:int
    person:str=Field(min_length=1,max_length=64)
    key:MaskPathKey
    at:FiniteFloat
    box:list[FiniteFloat]=Field(min_length=4,max_length=4)


@app.post("/api/projects/{pid}/mask-retrack/{shot_id}")
def retrack_mask(pid:str,shot_id:str,data:MaskRetrack):
    """Return a proposed track. Only a subsequent plan edit can persist it."""
    from backend.mask_frames import _proxy
    from algorithms.optimization.mosaic import editable
    doc=require(pid)
    if data.rev!=doc["rev"]:
        raise ValueError("工程已更新，请重新打开打码设置")
    shot=next((s for s in doc["shots"] if s["id"]==shot_id and editable(s)),None)
    if shot is None:
        raise HTTPException(404,"打码镜头不存在")
    start,end=shot["start"],shot["end"]
    if not 0<=data.at<round(end-start,6) or not 0<=start<end:
        raise ValueError("重新跟踪的时间超出镜头范围")
    x,y,w,h=data.box
    if not (0<=x<1 and 0<=y<1 and w>.00001 and h>.00001 and x+w<=1.000001 and y+h<=1.000001):
        raise ValueError("请在画面内框选要跟踪的区域")
    sample=next((s for s in projects.mask_samples(doc,data.person) if s["id"]==shot_id),None)
    if not sample or (data.person,data.key) not in zip(sample["mosaic_owners"],sample["mosaic_keys"]):
        raise ValueError("原打码轨迹已改变，请重新选择")
    if sample["mosaic_full"] and len(sample["mosaic_people"])>1:
        raise ValueError("多人共用全画面遮挡，请先逐一核对人物")
    video=next((v for v in doc["videos"] if v["id"]==shot["video"] and v["role"]==shot["role"]),None)
    if not video:
        raise ValueError("找不到当前镜头的预览素材")
    name=video.get("proxy")
    source=_proxy(pid,name)

    def run(progress):
        from algorithms.detection.mask_retrack import track
        def check():
            if projects.get(pid)["rev"]!=data.rev or _proxy(pid,name)!=source:
                raise ValueError("跟踪期间素材或工程已更新，请重新选择")
        check()
        segment=track(source[0],start,end,data.at,data.box,progress)
        check()
        return dict(rev=data.rev,segment=segment)

    return enqueue(run)


@app.get("/api/projects/{pid}/mask-frame/{shot_id}")
def mask_frame(pid:str,shot_id:str,at:FiniteFloat,request:Request):
    """Fallback for a failed HTML video seek. The editor paints the mask."""
    from backend import mask_frames
    if request.headers.get("sec-fetch-site") in {"cross-site","same-site"}:
        raise HTTPException(403,"请从本机工作台预览")
    try:
        data=mask_frames.jpeg(pid,shot_id,at)
    except KeyError:
        raise HTTPException(404,"打码镜头不存在") from None
    except BlockingIOError:
        raise HTTPException(429,"正在读取预览帧，请稍后重试") from None
    return Response(data,media_type="image/jpeg",headers={"Cross-Origin-Resource-Policy":"same-origin"})


@app.post("/api/projects/{pid}/mask-images")
async def save_mask_image(pid:str,request:Request):
    from backend.mask_assets import store_image
    require(pid)
    limit=4*1024*1024
    if request.headers.get("content-type","") not in ("image/png","image/jpeg"):
        raise ValueError("请使用 PNG 或 JPEG 图片")
    data=bytearray()
    async for block in request.stream():
        if len(data)+len(block)>limit:
            raise ValueError("图片大小不能超过 4 MB")
        data.extend(block)
    return dict(style=store_image(pid,bytes(data)))


@app.get("/api/projects/{pid}/mask-images/{key}.png")
def mask_image(pid:str,key:str):
    from backend.mask_assets import image_path
    require(pid)
    return FileResponse(image_path(pid,"image:"+key),media_type="image/png")


@app.post("/api/projects/{pid}/phone")
def start_phone(pid:str):
    from backend import phone
    require(pid)
    return phone.start(pid)


@app.get("/api/projects/{pid}/phone/{token}")
def phone_state(pid:str,token:str):
    from backend import phone
    return phone.status(pid,token)


@app.post("/api/projects/{pid}/phone/{token}/cancel")
def cancel_phone(pid:str,token:str):
    from backend import phone
    return phone.cancel(pid,token)

@app.post("/api/import")
def create(main:list[UploadFile]=File(...),alt:list[UploadFile]|None=File(None),title:str=Form("")):
    pid=uuid4().hex[:16]
    folder=PROJECTS/pid
    items=[("main",f) for f in main]+[("alt",f) for f in alt or []]
    if not main or len(items)>24:raise ValueError("请选择主片，每个工程最多 24 段素材")
    total=sum(f.size or 0 for role,f in items)
    if shutil.disk_usage(PROJECTS).free<total*2+500*1024**2:
        raise ValueError("本机可用空间不足，请减少导入素材")
    doc=projects.make(pid,title.strip()[:70] or Path(main[0].filename or "我的工程").stem[:70])
    (folder/"raw").mkdir(parents=True)
    sources=[]
    try:
        for i,(role,f) in enumerate(items,1):
            name=Path(f.filename or "").name
            ext=Path(name).suffix.lower()
            if ext not in {".mp4",".mov",".m4v",".mkv",".webm",".avi"} or not f.size:
                raise ValueError("请导入非空 MP4、MOV、M4V、MKV、WebM 或 AVI 视频")
            vid=f"v{i}"
            source="raw/"+vid+ext
            with (folder/source).open("xb") as out:shutil.copyfileobj(f.file,out,1024**2)
            sources.append((vid,name,role,source))
    except Exception:
        shutil.rmtree(folder,ignore_errors=True)
        raise
    def run(progress):
        try:
            progress(.005,"加载本地人物模型")
            try:
                from algorithms.detection.faces import FaceIndex
                faces=FaceIndex(folder)
            except Exception:
                logger.exception("Face detection unavailable")
                doc["warning"]="人脸模型不可用，请逐镜头复核人物。"
                faces=None
            try:
                from algorithms.detection.body_models import BodyModels
                from algorithms.detection.reid import BodyIndex
                bodies=BodyIndex(folder,BodyModels())
            except Exception:
                logger.exception("Body tracking unavailable")
                doc["warning"]+="全身追踪与外观重识别不可用，请运行 setup.bat 并重新导入。"
                bodies=None
            projects.ingest(doc,sources,folder,faces,progress,bodies=bodies)
            projects.decisions(doc)
            projects.save(doc,create=True)
            return {"pid":pid}
        except Exception:
            shutil.rmtree(folder,ignore_errors=True)
            raise
    return enqueue(run)

class Playback(BaseModel):
    rev:int


@app.post("/api/projects/{pid}/playback")
def playback_start(pid:str,data:Playback):
    from backend import playback
    doc=require(pid)
    if doc["rev"]!=data.rev:raise ValueError("工程已更新，请重新打开")
    return enqueue(lambda progress: playback.screen(doc,progress))


@app.get("/api/projects/{pid}/playback/{rev}")
def playback_file(pid:str,rev:int):
    from backend import playback
    doc=require(pid)
    file=playback.location(doc)
    if doc["rev"]!=rev or not file.is_file():raise HTTPException(404)
    return FileResponse(file,media_type="video/mp4")


class Export(BaseModel):
    rev:int
    mute:bool|None=None
    audio_mode:Literal["mute","follow","main"]|None=None
    align:bool=False
    preview:bool=False
    draft:str|None=None
    approve:bool=False
    reviewed:list[int]=Field(default_factory=list)

@app.post("/api/projects/{pid}/export")
def render(pid:str,data:Export):
    doc=require(pid)
    if doc["rev"]!=data.rev:raise ValueError("工程已变化，请重新预览")
    mode=data.audio_mode or ("follow" if data.mute is False else "mute")
    if data.mute is True:mode="mute"
    align=data.align or mode=="main"
    if data.draft is not None and (data.preview or not re.fullmatch("[0-9a-f]{24}",data.draft)):
        raise ValueError("无效的试映文件")
    projects.clips_for(doc,mode,align)
    return enqueue(lambda progress: privacy.render(doc,mode,align,data.preview,data.draft,
                                                    data.approve,data.reviewed,progress))


@app.get("/api/projects/{pid}/privacy")
def privacy_report(pid:str):
    return privacy.latest(require(pid))


class Rescan(BaseModel):
    rev:int
    filename:str


@app.post("/api/projects/{pid}/privacy")
def rescan(pid:str,data:Rescan):
    doc=require(pid)
    if data.rev!=doc["rev"]:raise ValueError("工程已变化，请重新合成")
    return enqueue(lambda progress: privacy.rescan(doc,data.filename,progress))

class VoiceRange(BaseModel):
    id:int
    start:FiniteFloat=Field(ge=0)
    end:FiniteFloat=Field(gt=0)


class Protect(BaseModel):
    rev:int
    report:str=Field(pattern="^[a-f0-9]{24}$")
    selected:list[int]=Field(min_length=1)
    intervals:list[VoiceRange]=Field(default_factory=list)


@app.post("/api/projects/{pid}/protect")
def protect(pid:str,data:Protect):
    doc=require(pid)
    if data.rev!=doc["rev"]:raise ValueError("工程已变化，请重新合成")
    intervals=[i.model_dump() for i in data.intervals]
    return enqueue(lambda progress: privacy.protect(doc,data.report,data.selected,progress,intervals))


@app.get("/api/projects/{pid}/draft/{name}")
def draft(pid:str,name:str):
    doc=require(pid)
    if not re.fullmatch(rf"{doc['rev']}-(main|follow|mute)(-fit)?-[0-9a-f]{{24}}\.mp4",name):
        raise HTTPException(404)
    file=PROJECTS/doc["id"]/"draft"/name
    if not file.is_file():raise HTTPException(404)
    return FileResponse(file,media_type="video/mp4")

@app.get("/api/output/{filename}")
def output(filename:str):
    if not re.fullmatch(r"Recut-(?:demo|edge|sync|[a-f0-9]{16})-[a-f0-9]{8}\.mp4",filename) or not (OUT/filename).is_file():
        raise HTTPException(404)
    return FileResponse(OUT/filename,media_type="video/mp4")

@app.get("/media/{pid}/{kind}/{name}")
def media(pid:str,kind:str,name:str):
    if not re.fullmatch(r"demo|edge|sync|[0-9a-f]{16}",pid) or kind not in {"faces","proxy","thumbs"} or not re.fullmatch(r"[\w-]+\.(?:jpg|jpeg|png|mp4)",name):
        raise HTTPException(404)
    file=(PROJECTS/pid/kind/name).resolve()
    if not file.is_relative_to(PROJECTS.resolve()) or not file.is_file():raise HTTPException(404)
    return FileResponse(file)

app.mount("/", StaticFiles(directory=ROOT/"frontend",html=True), name="editor")
