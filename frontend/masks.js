'use strict';
const maskPresets=[
  {id:'pixel',title:'经典像素'},{id:'coarse',title:'大颗粒'},{id:'blur',title:'柔焦'},
  {id:'black',title:'深色遮挡'},{id:'smile',title:'小太阳'},{id:'kitten',title:'小橘猫'}
];
function maskImage(pid,style){
  if(style==='kitten'||style==='smile')return '/masks/'+style+'.png';
  if(/^image:[a-f0-9]{32}$/.test(style))return '/api/projects/'+pid+'/mask-images/'+style.slice(6)+'.png';
  return '';
}

// Both the style picker and the editor draw into an opaque back buffer.
// A missing picture always covers its region while it loads.
function createMaskPainter(onload){
  const frame=document.createElement('canvas'),grid=document.createElement('canvas'),assets=new Map();
  const ctx=frame.getContext('2d',{alpha:false}),small=grid.getContext('2d',{alpha:false});
  function fit(canvas,w,h){
    if(canvas.width!==w)canvas.width=w;
    if(canvas.height!==h)canvas.height=h;
  }
  function paint(canvas,source,rects,specs,widest,pid,hidden=[]){
    const w=source.videoWidth||source.naturalWidth||source.width;
    const h=source.videoHeight||source.naturalHeight||source.height;
    if(!w||!h||!rects.length||rects.some(r=>!r))return;
    fit(frame,w,h);
    ctx.drawImage(source,0,0,w,h);
    rects.forEach(([x,y,a,b],i)=>{
      if(hidden[i]===true)return;
      const {style='pixel',strength=100}=specs[i]||{};
      const asset=maskImage(pid,style);
      ctx.save();ctx.beginPath();ctx.rect(x,y,a,b);ctx.clip();
      ctx.fillStyle='#171922';ctx.fillRect(x,y,a,b);
      if(asset){
        if(!assets.has(asset)){
          const img=new Image();assets.set(asset,img);
          img.onload=onload;img.src=asset;
        }
        const img=assets.get(asset);
        if(img.complete&&img.naturalWidth){
          const scale=Math.max(a/img.naturalWidth,b/img.naturalHeight);
          const u=img.naturalWidth*scale,v=img.naturalHeight*scale;
          ctx.drawImage(img,x+(a-u)/2,y+(b-v)/2,u,v);
        }
      }else if(['pixel','coarse','blur'].includes(style)){
        const width=Array.isArray(widest)?widest[i]:widest;
        const block=Math.max(8,2*Math.ceil(width*(strength/100)/(style==='pixel'?16:8)));
        fit(grid,Math.ceil(w/block),Math.ceil(h/block));
        small.imageSmoothingQuality='high';
        small.fillStyle='#171922';small.fillRect(0,0,grid.width,grid.height);
        small.drawImage(source,0,0,w/block,h/block);
        ctx.imageSmoothingEnabled=style==='blur';
        ctx.drawImage(grid,0,0,grid.width*block,grid.height*block);
      }
      ctx.restore();
    });
    fit(canvas,w,h);
    canvas.getContext('2d',{alpha:false}).drawImage(frame,0,0);
  }
  paint.clear=()=>{for(const img of assets.values())img.onload=null;assets.clear()};
  return paint;
}

function useMasks({p,modal,inspect,byId,camera,api,maskRect,personLabel,pause,setMask,saving,shotNo,pos}){
  const {ref,computed,watch,nextTick}=Vue;
  const person=ref(''),samples=ref([]),pick=ref(0),style=ref('pixel'),size=ref(100),strength=ref(100);
  const localOnly=ref(false),sizes=ref({}),playing=ref(false),time=ref(0);
  const loading=ref(false),message=ref(''),ready=ref(false),recent=ref([]),uploading=ref(false);
  const ticket=ref(null),phoneMode=ref(false),seconds=ref(0),handles=ref([]),dragging=ref('');
  const offsets=ref({}),active=ref(0),seeking=ref(false);
  const retracks=ref({}),selecting=ref(false),selection=ref(null),tracking=ref(false),fraction=ref(0);
  const shot=computed(()=>samples.value[pick.value]);
  const origin=computed(()=>byId.value[shot.value?.id]);
  const span=computed(()=>origin.value?origin.value.end-origin.value.start:0);
  const selectedName=computed(()=>personLabel(person.value));
  const key=computed(()=>shot.value?.id);
  const linkFor=s=>!s?.mosaic_full&&s?.mosaic_links?.[person.value];
  const link=computed(()=>linkFor(shot.value));
  const matches=computed(()=>samples.value.flatMap((s,i)=>linkFor(s)?[i]:[]));
  const linkLabel=s=>s.mosaic_full?'整屏':linkFor(s)?.kind==='selection'?'框选匹配':
    linkFor(s)?.camera?'换机位跟踪':linkFor(s)?'跨镜头跟踪':'';
  function nextMatch(){
    const list=matches.value;
    const index=list.find(i=>i>pick.value)??list[0];
    if(index!=null)chooseShot(index,0);
  }
  const title=s=>maskPresets.find(v=>v.id===s)?.title||'自选图片';
  const summary=id=>{
    const spec=p.value.settings.mosaic_styles?.[id]||{};
    const current=inspect.value?.id;
    const used=p.value.plan.find(c=>c.id===current)?.use??current;
    const n=spec.sizes?.[used]??spec.size??100;
    return title(spec.style||'pixel')+' · '+n+'%';
  };
  const imageUrl=s=>maskImage(p.value.id,s);
  const canStrength=computed(()=>['pixel','coarse','blur'].includes(style.value));
  const originalCoverage=computed(()=>sizes.value[key.value]??size.value);
  const ownerTracks=computed(()=>shot.value?.mosaic_owners.flatMap((id,i)=>id===person.value?[i]:[])||[]);
  const pathIndex=computed(()=>ownerTracks.value.includes(active.value)?active.value:ownerTracks.value[0]);
  const trackKey=computed(()=>shot.value?.mosaic_keys?.[pathIndex.value]);
  const chain=computed(()=>retracks.value[key.value]?.[trackKey.value]||[]);
  const part=computed(()=>chain.value.findLast(item=>item.start<=maskMotion.round(time.value)));
  const nextStart=computed(()=>chain.value.find(item=>item.start>maskMotion.round(time.value))?.start??Infinity);
  const loss=computed(()=>part.value?.lost!=null&&part.value.lost<nextStart.value?part.value.lost:null);
  const coverage=computed(()=>part.value?.size??originalCoverage.value);
  const allPoints=computed(()=>part.value?part.value.points||[]:offsets.value[key.value]?.[trackKey.value]||[]);
  const points=computed(()=>allPoints.value.filter(([t])=>t<nextStart.value));
  const markers=computed(()=>{
    const original=offsets.value[key.value]?.[trackKey.value]||[];
    return [original,...chain.value.map(item=>item.points||[])].flatMap((rows,i)=>
      rows.filter(([t])=>t<(chain.value[i]?.start??Infinity)));
  });
  const pointIndex=computed(()=>maskMotion.findPoint(points.value,time.value));
  const adjusted=id=>Object.keys(offsets.value[id]||{}).length>0;
  const reselected=id=>Object.keys(retracks.value[id]||{}).length>0;
  const combined=computed(()=>shot.value?.mosaic_full&&shot.value.mosaic_people.length>1);
  const canResize=computed(()=>!!shot.value&&(!shot.value.mosaic_full||!!part.value));
  const gaps=computed(()=>layout.value[pathIndex.value]?.absent||[]);
  const returns=computed(()=>layout.value[pathIndex.value]?.resumed||[]);
  const away=computed(()=>maskMotion.awayAt(gaps.value,time.value));
  const nextGap=computed(()=>gaps.value.find(([a])=>a>=time.value)??gaps.value[0]);
  const returnTime=computed(()=>returns.value.find(t=>t>=maskMotion.round(time.value))??returns.value.at(-1));
  const locked=computed(()=>!canResize.value||!ready.value||seeking.value||!!away.value||
    maskMotion.protectedAt(layout.value[pathIndex.value].raw,time.value));
  const canMove=computed(()=>!locked.value&&!!trackKey.value&&!playing.value&&
    !maskMotion.protectedAt(layout.value[pathIndex.value].base,time.value));
  const layout=computed(()=>{
    const s=shot.value;
    if(!s)return [];
    const tracks=Vue.toRaw(s.mosaic).map((path,i)=>{
      const k=s.mosaic_keys[i];
      const absent=s.mosaic_absent?.[i],resumed=s.mosaic_resumed?.[i];
      if(s.mosaic_owners[i]===person.value){
        return maskMotion.compose(path,originalCoverage.value,offsets.value[s.id]?.[k],retracks.value[s.id]?.[k],absent,resumed);
      }
      // Other people's samples already contain their planned paths.
      const item=maskMotion.compose(path,100,[],[],absent,resumed);
      if(s.mosaic_widths){
        item.initial=s.mosaic_base_widths[i];
        item.widths=s.mosaic_widths[i].slice(1);
        const other=p.value.settings.mosaic_styles?.[s.mosaic_owners[i]];
        if(other?.retracks?.[s.id]?.[k]?.[0]?.start===0)item.widths.unshift(s.mosaic_widths[i][0]);
      }
      return item;
    });
    const widest=Math.max(...tracks.map(x=>x.initial));
    for(const item of tracks)if(item.widths[0]?.[0]!==0)item.widths.unshift([0,widest]);
    return tracks;
  });
  let surface,video,raf,epoch=0,session=0,timer,loadTimer,originalTime=0,drag,pausedAt;
  let tileSource=null,still=null,request=null,scrubTimer,frameTimer;
  const frameMode=ref(false);
  const tiles=new Map();
  const preview=createMaskPainter(draw);
  const examples=createMaskPainter(showExamples);
  function tileRef(id,element){
    if(element)tiles.set(id,element);else tiles.delete(id);
  }
  function showExamples(){
    if(!tileSource)return;
    for(const preset of maskPresets){
      const canvas=tiles.get(preset.id);
      if(canvas)examples(canvas,tileSource,[[0,0,168,112]],[{style:preset.id}],168,p.value.id);
    }
  }
  function sampleTiles(rect,source,width,height){
    // A close crop of the very same frame makes the preset samples comparable.
    const [x,y,w,h]=rect;
    const a=Math.min(width,Math.max(w,h*1.5));
    const b=Math.min(height,a/1.5);
    const u=Math.min(width-a,Math.max(0,x+w/2-a/2));
    const v=Math.min(height-b,Math.max(0,y+h/2-b/2));
    tileSource=document.createElement('canvas');tileSource.width=168;tileSource.height=112;
    tileSource.getContext('2d').drawImage(source,u,v,a,b,0,0,168,112);
    showExamples();
  }
  function draw(){
    if(!surface||!shot.value||(!still&&(!video||video.readyState<2||video.seeking)))return;
    const w=still?.width||video.videoWidth,h=still?.height||video.videoHeight;
    const t=maskMotion.round(still?time.value:pausedAt??(video.currentTime-origin.value.start));
    if(t<-.001||t>=span.value)return;
    const tracks=layout.value;
    const rects=tracks.map(track=>maskRect(track.shown,Math.max(0,t),w,h));
    const widths=tracks.map(track=>maskMotion.widthAt(track.widths,t)*w);
    if(rects.some(r=>!r))return;
    const specs=shot.value.mosaic_owners.map(id=>id===person.value?
      {style:style.value,strength:strength.value}:p.value.settings.mosaic_styles?.[id]||{});
    const choosing=selecting.value&&!tracking.value;
    const hidden=tracks.map((track,i)=>(choosing&&i===pathIndex.value)||!!maskMotion.awayAt(track.absent,t));
    preview(surface,still||video,rects,specs,widths,p.value.id,hidden);
    if(choosing)return;
    if(!tileSource)sampleTiles(rects[pathIndex.value],still||video,w,h);
    handles.value=ownerTracks.value.flatMap((i,n)=>{
      if(hidden[i]||maskMotion.protectedAt(tracks[i].raw,t))return [];
      const [x,y,a,b]=rects[i];
      return [{i,n,style:{left:100*x/w+'%',top:100*y/h+'%',width:100*a/w+'%',height:100*b/h+'%'},
               movable:!!shot.value.mosaic_keys?.[i]&&!maskMotion.protectedAt(tracks[i].base,t)}];
    });
    time.value=Math.max(0,t);
    seeking.value=false;
    clearTimeout(loadTimer);
    ready.value=true;
  }
  function stop(){
    cancelAnimationFrame(raf);
    clearTimeout(frameTimer);clearTimeout(scrubTimer);
    request?.abort();request=null;
    video?.pause();playing.value=false;
  }
  function releaseVideo(){
    clearTimeout(loadTimer);
    if(video){
      video.onloadedmetadata=video.onseeked=video.onloadeddata=video.oncanplay=video.onerror=video.onended=null;
      video.removeAttribute('src');video.load();video.remove();video=null;
    }
  }
  function disposePlayer(){
    stop();releaseVideo();still?.close();still=null;frameMode.value=false;
    ready.value=false;seeking.value=false;handles.value=[];tileSource=null;
  }
  // A second H.264 decoder can be unavailable on some devices. Decode the
  // same proxy locally, keeping at most one outstanding request per player.
  async function readFrame(at){
    request?.abort();
    const pending=request=new AbortController();
    try{
      const res=await fetch('/api/'+endpoint()+'/mask-frame/'+encodeURIComponent(key.value)+'?at='+at.toFixed(6),
        {signal:pending.signal});
      if(!res.ok)throw Error();
      const image=await createImageBitmap(await res.blob());
      if(request!==pending){image.close();return false}
      still?.close();still=image;time.value=at;request=null;draw();
      return true;
    }catch{
      if(request===pending){stop();seeking.value=false;message.value='预览读取失败，请重试或检查本地视频。'}
      return false;
    }
  }
  function playFrames(){
    const end=Math.max(0,span.value-.045);
    const start=time.value>=end-.04?0:time.value;
    const clock=performance.now();
    playing.value=true;
    async function tick(){
      const now=performance.now(),at=Math.min(end,start+(now-clock)/1000);
      if(!await readFrame(at)||!playing.value)return;
      if(at>=end){stop();return}
      frameTimer=setTimeout(tick,Math.max(0,100-(performance.now()-now)));
    }
    tick();
  }
  function chooseShot(i,at=null){
    if(selecting.value)return;
    endDrag();disposePlayer();pick.value=Number(i);time.value=0;message.value='';
    active.value=ownerTracks.value[0];
    if(sizes.value[key.value]!=null)localOnly.value=true;
    if(!origin.value)return;
    const item=origin.value;
    const v=video=document.createElement('video');
    v.muted=true;v.playsInline=true;v.preload='auto';
    v.setAttribute('aria-hidden','true');v.className='maskDecoder';
    document.body.appendChild(v);
    const start=at??Math.min(span.value*.36,1.5);
    v.oncanplay=v.onseeked=v.onloadeddata=draw;
    v.onended=stop;
    const atTime=clampTime(start);
    function switchToFrames(){
      if(video!==v)return;
      const position=ready.value?time.value:atTime;
      stop();releaseVideo();frameMode.value=true;readFrame(position);
    }
    v.onerror=switchToFrames;
    v.src='/media/'+p.value.id+'/'+camera(item.video).proxy+'?mask';
    seekVideo(atTime);
    loadTimer=setTimeout(()=>{if(!ready.value)switchToFrames()},650);
  }
  const clampTime=t=>Math.min(Math.max(0,maskMotion.round(span.value)-.000001),Math.max(0,maskMotion.round(+t)));
  function seekVideo(at){
    // Browsers may truncate a seek by one microsecond, crossing a discrete
    // switch. Seek just inside the frame and use the requested edit clock.
    pausedAt=at;
    video.currentTime=Math.min(origin.value.end-.000001,origin.value.start+at+.00005);
  }
  function seek(t){
    if(selecting.value)return;
    endDrag();stop();seeking.value=true;
    const at=clampTime(t);
    if(video)seekVideo(at);
    else if(frameMode.value)scrubTimer=setTimeout(()=>readFrame(at),40);
  }
  async function toggle(){
    if(seeking.value||drag||selecting.value)return;
    if(playing.value){stop();draw();return}
    if(frameMode.value){stop();playFrames();return}
    const v=video;
    if(!v)return;
    if(time.value>=span.value-.08)seek(0);
    try{
      pausedAt=null;
      await v.play();
      if(video!==v||v.paused)return;
      playing.value=true;
      function tick(){
        if(video!==v||!playing.value)return;
        if(v.currentTime>=origin.value.end-.02){stop();seek(span.value-.05);return}
        draw();raf=requestAnimationFrame(tick);
      }
      tick();
    }catch(e){if(video===v&&e.name!=='AbortError')message.value='无法播放，请拖动时间条预览。'}
  }
  // Keep selection and server results local to this dialog until Apply.
  let gesture=null,run=0;
  const prior=new WeakMap();
  const selectionStyle=computed(()=>{
    if(!selection.value)return;
    const [x,y,w,h]=selection.value;
    return {left:x*100+'%',top:y*100+'%',width:w*100+'%',height:h*100+'%'};
  });
  const canSelect=computed(()=>ready.value&&!seeking.value&&!combined.value&&!!trackKey.value&&
    !uploading.value&&!saving.value&&!phoneMode.value&&!dragging.value);
  function beginSelection(){
    if(!canSelect.value||selecting.value)return;
    stop();draw();
    selecting.value=true;selection.value=null;message.value='';draw();
  }
  function conceal(){
    // Never leave a selection frame onscreen while seeking or changing modes.
    if(surface)surface.getContext('2d',{alpha:false}).clearRect(0,0,surface.width,surface.height);
  }
  function cancelSelection(){
    ++run;gesture=null;selection.value=null;message.value='';
    selecting.value=false;tracking.value=false;conceal();draw();
  }
  function cursor(e,bounds){
    const clip=x=>Math.max(0,Math.min(1,x));
    return [clip((e.clientX-bounds.left)/bounds.width),clip((e.clientY-bounds.top)/bounds.height)];
  }
  function startBox(e){
    if(!selecting.value||tracking.value||gesture||e.isPrimary===false||e.button!==0)return;
    const bounds=surface.getBoundingClientRect();
    gesture={id:e.pointerId,bounds,from:cursor(e,bounds)};
    e.currentTarget.setPointerCapture(e.pointerId);
    selection.value=null;
  }
  function moveBox(e){
    if(!gesture||gesture.id!==e.pointerId)return;
    const [x,y]=gesture.from,[u,v]=cursor(e,gesture.bounds);
    selection.value=[Math.min(x,u),Math.min(y,v),Math.abs(x-u),Math.abs(y-v)].map(maskMotion.round);
  }
  function finishBox(e){
    if(!gesture||gesture.id!==e.pointerId)return;
    if(e.type!=='pointerup'){gesture=null;selection.value=null;return}
    moveBox(e);gesture=null;
    message.value='';
    const [,,w,h]=selection.value;
    if(w*surface.width<12||h*surface.height<12){
      selection.value=null;message.value='选框太小，请按住拖动，框住整张脸。';
    }
  }
  function updateChain(list){
    const sid=key.value,k=trackKey.value;
    const paths={...retracks.value[sid]};
    if(list.length)paths[k]=list;
    else delete paths[k];
    if(Object.keys(paths).length)retracks.value[sid]=paths;
    else delete retracks.value[sid];
    tileSource=null;
  }
  function removePart(){
    if(!part.value||seeking.value||drag)return;
    stop();
    const current=part.value,old=prior.get(Vue.toRaw(current));
    updateChain(chain.value.flatMap(item=>item===current?(old?[old]:[]):[item]));
  }
  async function follow(){
    if(!selecting.value||!selection.value||gesture||tracking.value)return;
    const token=++run,rev=p.value.rev,at=time.value;
    const body={rev,person:person.value,key:trackKey.value,at,box:selection.value};
    tracking.value=true;fraction.value=0;message.value='';conceal();draw();
    try{
      const {job}=await api(endpoint()+'/mask-retrack/'+encodeURIComponent(key.value),body);
      while(run===token){
        const result=await api('jobs/'+job);
        if(run!==token)return;
        if(result.state==='error')throw Error(result.message);
        if(result.state==='done'){
          if(result.rev!==p.value.rev)throw Error('工程已更新，请重新打开打码设置。');
          const item={...result.segment,size:100,points:[]};
          const previous=chain.value.find(x=>x.start===item.start);
          if(previous)prior.set(item,previous);
          const list=chain.value.filter(x=>x.start!==item.start);
          if(list.length>=32)throw Error('此遮挡框已有 32 段跟踪，请先移除不需要的段。');
          updateChain([...list,item].sort((a,b)=>a.start-b.start));
          cancelSelection();
          if(at!==item.start)seek(item.start);
          return;
        }
        fraction.value=Math.round(100*result.fraction);
        await new Promise(resolve=>setTimeout(resolve,250));
      }
    }catch(e){
      if(run===token){tracking.value=false;message.value=e.message;draw()}
    }
  }
  function scaleTo(n){
    n=Math.min(180,Math.max(75,Math.round(+n)));
    if(part.value)part.value.size=n;
    else if(localOnly.value)sizes.value[key.value]=n;
    else {size.value=n;sizes.value={}}
  }
  function changeScope(on){
    if(on===localOnly.value)return;
    // Switching scopes is non-destructive until the user moves the slider.
    localOnly.value=on;
  }
  function selectTrack(i){
    if(!ownerTracks.value.includes(i))return;
    if(active.value!==i){active.value=i;tileSource=null;draw()}
  }
  function replacePoints(rows){
    const id=key.value,k=trackKey.value;
    if(!id||!k)return;
    if(part.value){part.value.points=rows;return}
    const tracks={...offsets.value[id]};
    if(rows.length)tracks[k]=rows;
    else delete tracks[k];
    if(Object.keys(tracks).length)offsets.value[id]=tracks;
    else delete offsets.value[id];
  }
  function clearPositions(){
    stop();
    replacePoints([]);
  }
  function removePoint(){
    const i=pointIndex.value;
    if(i>=0)replacePoints(allPoints.value.filter((_,n)=>n!==i));
  }
  function savePosition(t,dx,dy){
    if(allPoints.value.length>=128&&maskMotion.findPoint(allPoints.value,t)<0){
      message.value='这条轨迹已有 128 个修正点，请先删除不需要的点。';return;
    }
    replacePoints(maskMotion.setPoint(allPoints.value,t,dx,dy));
  }
  function originalHere(){
    if(canMove.value)savePosition(time.value,0,0);
  }
  function startDrag(e,i,mode){
    if(drag||!surface||!ready.value||seeking.value||playing.value||e.button!==0||e.isPrimary===false)return;
    selectTrack(i);
    if(locked.value||(mode==='move'&&!canMove.value))return;
    stop();
    const box=surface.getBoundingClientRect(),t=maskMotion.round(time.value);
    const track=layout.value[i],raw=maskMotion.at(track.raw,t);
    e.currentTarget.focus({preventScroll:true});
    e.currentTarget.setPointerCapture(e.pointerId);
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,mode,t,box,
      w:raw[3]*box.width,h:raw[4]*box.height,scale:coverage.value,
      previous:allPoints.value,oldScale:size.value,oldSizes:{...sizes.value},
      base:maskMotion.at(track.base,t),shown:maskMotion.at(track.shown,t)};
    dragging.value=mode;
  }
  function moveDrag(e){
    if(!drag||drag.id!==e.pointerId)return;
    const {x,y,w,h,scale,t,mode,box,base,shown}=drag;
    const dx=e.clientX-x,dy=e.clientY-y;
    if(!drag.moved&&Math.hypot(dx,dy)<1.5)return;
    drag.moved=true;
    if(mode==='resize'){
      scaleTo(scale+200*(dx*w+dy*h)/(w*w+h*h));
    }else{
      savePosition(t,...maskMotion.translate(base,shown,dx/box.width,dy/box.height));
    }
  }
  function endDrag(e){
    if(e&&drag&&drag.id!==e.pointerId)return;
    drag=null;dragging.value='';
  }
  function cancelDrag(e){
    if(!drag||drag.id!==e.pointerId)return;
    if(drag.mode==='move')replacePoints(drag.previous);
    else if(part.value)part.value.size=drag.scale;
    else {size.value=drag.oldScale;sizes.value=drag.oldSizes}
    endDrag(e);
  }
  function nudge(e,i){
    const dir={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[e.key];
    if(!dir||drag||!surface)return;
    e.preventDefault();selectTrack(i);
    if(!canMove.value)return;
    const t=maskMotion.round(time.value),step=e.shiftKey?10:1;
    const base=maskMotion.at(layout.value[i].base,t),shown=maskMotion.at(layout.value[i].shown,t);
    savePosition(t,...maskMotion.translate(base,shown,dir[0]*step/surface.width,dir[1]*step/surface.height));
  }
  watch([layout,style,strength],draw,{flush:'post'});
  const endpoint=()=> 'projects/'+p.value.id;
  function addImage(id){
    recent.value=[id,...recent.value.filter(x=>x!==id)].slice(0,8);
    style.value=id;
  }
  function chooseStyle(id){style.value=id;message.value=''}
  async function importFile(file){
    if(!file||uploading.value)return;
    const own=epoch;
    uploading.value=true;message.value='';
    let bitmap;
    try{
      if(file.size>30*1024**2||!file.type.startsWith('image/')||/svg/i.test(file.type))
        throw Error('请选择 30 MB 以内的普通照片。');
      try{bitmap=await createImageBitmap(file,{imageOrientation:'from-image'})}
      catch{throw Error('浏览器无法读取这张图片，请尝试 JPG、PNG 或 WebP。')}
      const scale=Math.min(1,1024/Math.max(bitmap.width,bitmap.height));
      const temp=document.createElement('canvas');
      temp.width=Math.max(1,Math.round(bitmap.width*scale));temp.height=Math.max(1,Math.round(bitmap.height*scale));
      const ctx=temp.getContext('2d',{alpha:false});
      ctx.fillStyle='#171922';ctx.fillRect(0,0,temp.width,temp.height);
      ctx.drawImage(bitmap,0,0,temp.width,temp.height);
      const blob=await new Promise(resolve=>temp.toBlob(resolve,'image/png'));
      if(!blob)throw Error('图片处理失败，请重选。');
      if(own!==epoch)return;
      const response=await fetch('/api/'+endpoint()+'/mask-images',{method:'POST',headers:{'X-ReCut':'1'},body:blob});
      const data=await response.json();
      if(!response.ok)throw Error(data.detail||'本地图片导入失败');
      if(own===epoch)addImage(data.style);
    }catch(e){if(own===epoch)message.value=e.message}
    finally{bitmap?.close();if(own===epoch)uploading.value=false}
  }
  function stopPhone(){
    ++session;clearTimeout(timer);phoneMode.value=false;
    if(ticket.value){
      const url=ticket.value.api+'/cancel';
      ticket.value=null;
      fetch('/api/'+url,{method:'POST',headers:{'X-ReCut':'1'},keepalive:true}).catch(()=>{});
    }
  }
  window.addEventListener('pagehide',stopPhone);
  async function phone(){
    stopPhone();message.value='';phoneMode.value=true;
    const my=session,url=endpoint()+'/phone';
    try{
      const item=await api(url,{});
      item.api=url+'/'+item.token;
      if(my!==session){api(item.api+'/cancel',{}).catch(()=>{});return}
      ticket.value=item;
      const until=Date.now()+item.expires_in*1000;
      seconds.value=item.expires_in;
      async function poll(){
        if(my!==session)return;
        try{
          const result=await api(item.api);
          if(my!==session)return;
          seconds.value=Math.max(0,Math.ceil((until-Date.now())/1000));
          if(result.state==='received'){
            ticket.value=null;stopPhone();addImage(result.style);return
          }
          if(result.state!=='waiting'||seconds.value===0)throw Error('二维码已过期，请重新选择手机相册。');
          timer=setTimeout(poll,950);
        }catch(e){if(my===session){stopPhone();message.value=e.message}}
      }
      timer=setTimeout(poll,950);
    }catch(e){if(my===session){stopPhone();message.value=e.message}}
  }
  async function open(id,here=false){
    if(saving.value)return;
    pause();const own=++epoch;
    person.value=id;loading.value=true;message.value='';uploading.value=false;
    const spec=p.value.settings.mosaic_styles?.[id]||{};
    style.value=spec.style||'pixel';strength.value=spec.strength||100;size.value=spec.size||100;
    offsets.value=JSON.parse(JSON.stringify(spec.offsets||{}));
    retracks.value=JSON.parse(JSON.stringify(spec.retracks||{}));
    sizes.value={...spec.sizes};pick.value=0;samples.value=[];recent.value=[];
    originalTime=pos.value;modal.value='masks';
    try{
      const data=await api(endpoint()+'/mask-samples/'+encodeURIComponent(id));
      if(own!==epoch)return;
      if(data.rev!==p.value.rev)throw Error('工程已更改，请重新打开工程。');
      samples.value=data.samples;
      recent.value=data.images;
      for(const sample of samples.value){
        // Discard stale corrections only on Apply. Reassigning a person may
        // have changed the evidence since the previous editing session.
        for(const edits of [offsets.value,retracks.value]){
          const tracks=edits[sample.id];
          if(!tracks)continue;
          for(const k of Object.keys(tracks)){
            if(!sample.mosaic_keys?.some((key,i)=>key===k&&sample.mosaic_owners[i]===id))delete tracks[k];
          }
          if(!Object.keys(tracks).length)delete edits[sample.id];
        }
      }
      if(style.value.startsWith('image:'))addImage(style.value);
      if(!data.samples.length){
        message.value='当前方案中没有符合条件的打码镜头。请核对人物标记、手动选择和其他人物的出镜限制。';
        return
      }
      let index=data.samples.findIndex(c=>(c.origin||c.id)===inspect.value?.id||c.id===inspect.value?.id);
      const inShot=index>=0;
      if(index<0)index=data.samples.findIndex(c=>!c.mosaic_review);
      if(index<0)index=data.samples.findIndex(c=>!c.mosaic_full);
      index=Math.max(0,index);
      localOnly.value=(here&&inShot)||sizes.value[data.samples[index].id]!=null;
      await nextTick();if(own!==epoch)return;
      chooseShot(index,inShot&&(here||originalTime>.05)?originalTime:null);
    }catch(e){if(own===epoch)message.value=e.message}
    finally{if(own===epoch)loading.value=false}
  }
  function reset(){
    if(part.value){part.value.size=100;return}
    if(localOnly.value)delete sizes.value[key.value];
    else{size.value=100;sizes.value={}}
    strength.value=100;
  }
  async function apply(){
    if(selecting.value||saving.value||!shot.value||uploading.value||!ready.value||phoneMode.value||seeking.value||drag)return;
    stop();
    const spec={style:style.value,size:size.value,strength:strength.value,sizes:{...sizes.value},
                offsets:JSON.parse(JSON.stringify(offsets.value)),retracks:JSON.parse(JSON.stringify(retracks.value))};
    if(await setMask(person.value,true,spec,shot.value.origin||key.value,time.value))modal.value='';
  }
  watch(modal,mode=>{
    if(mode==='masks')return;
    if(selecting.value)cancelSelection();
    ++epoch;endDrag();stopPhone();disposePlayer();preview.clear();examples.clear();
    retracks.value={};
    samples.value=[];tiles.clear();recent.value=[];offsets.value={};
  },{flush:'sync'});
  return {open,person,selectedName,summary,presets:maskPresets,style,title,chooseStyle,styles:recent,
    pick,samples,shot,shotNo,span,origin,time,ready,playing,toggle,seek,chooseShot,canStrength,frameMode,
    matches,link,linkLabel,nextMatch,
    canvasRef:el=>{surface=el},tileRef,handles,startDrag,moveDrag,endDrag,cancelDrag,dragging,
    points,markers,pointIndex,adjusted,locked,canMove,nudge,originalHere,removePoint,clearPositions,seeking,
    ownerTracks,pathIndex,selectTrack,
    chain,part,loss,gaps,returns,away,nextGap,returnTime,combined,reselected,canSelect,beginSelection,selecting,selection,selectionStyle,
    startBox,moveBox,finishBox,follow,cancelSelection,tracking,fraction,removePart,
    size,coverage,strength,localOnly,changeScope,scaleTo,canResize,sizes,reset,
    loading,message,uploading,importFile,imageUrl,phoneMode,ticket,seconds,phone,stopPhone,apply};
}
