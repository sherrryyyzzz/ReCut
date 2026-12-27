'use strict';
const {createApp,h,ref,computed,nextTick,watch}=Vue;
const glyphs={
  people:'M15 21v-2a5 5 0 00-5-5H7a5 5 0 00-5 5v2 M8.5 3a4 4 0 1 0 .01 0 M16 3.5a4 4 0 0 1 0 7.5 M22 21v-2a5 5 0 00-4-5',
  folder:'M3 5h7l2 2h9a1 1 0 011 1v11a1 1 0 01-1 1H3a1 1 0 01-1-1V6a1 1 0 011-1z',
  down:'m6 9 6 6 6-6',right:'m9 6 6 6-6 6',plus:'M12 5v14M5 12h14',x:'M6 6l12 12M6 18L18 6',
  shield:'M12 2l8 3v6q0 7-8 11-8-4-8-11V5zM8.5 12l2.5 2.5 5-5',
  export:'M12 15V3m-5 5 5-5 5 5M4 13v6a2 2 0 002 2h12a2 2 0 002-2v-6',
  pen:'M3 21l4-1L21 6l-3-3L4 17zM14 7l3 3',eye:'M2 12q10-16 20 0-10 16-20 0zM9 12a3 3 0 116 0 3 3 0 11-6 0',
  hidden:'M3 3l18 18M10 5q7-1 12 7a26 26 0 01-3 4M6 6q-2 1-4 6 6 10 15 6M9 10q-2 6 5 5',
  mosaic:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7zM6.5 4v5M17.5 15v5',
  photo:'M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2zM3 17l6-6 4 4 3-3 5 5M15 8a1.5 1.5 0 1 1 3 0 1.5 1.5 0 1 1-3 0',
  phone:'M8 2h8q2 0 2 2v16q0 2-2 2H8q-2 0-2-2V4q0-2 2-2zM11 18.5h2',
  film:'M3 3h18v18H3zM7 3v18M17 3v18M3 9h4M3 15h4M17 9h4M17 15h4M7 12h10',
  help:'M22 12a10 10 0 11-20 0 10 10 0 1 1 20 0M9 9a3 3 0 116 0c0 2-3 2-3 5m0 3h.1',
  clock:'M22 12a10 10 0 11-20 0 10 10 0 1 1 20 0M12 6v6l4 2',check:'M5 12l4 4L19 6',
  play:'M6 3l14 9-14 9z',pause:'M6 4h4v16H6zM14 4h4v16h-4z',prev:'M5 5v14M19 5L8 12l11 7z',next:'M19 5v14M5 5l11 7-11 7z',
  mute:'M3 9h4l5-5v16l-5-5H3zM16 9l6 6M16 15l6-6',sound:'M3 9h4l5-5v16l-5-5H3zM16 8q4 4 0 8M19 5q7 7 0 14',
  full:'M3 9V4h5m8 0h5v5m0 6v5h-5M8 20H3v-5',
  tune:'M3 6h4m4 0h10M3 12h11m4 0h3M3 18h4m4 0h10M7 6a2 2 0 104 0 2 2 0 10-4 0M14 12a2 2 0 104 0 2 2 0 10-4 0M7 18a2 2 0 104 0 2 2 0 10-4 0',
  move:'M12 3v18M3 12h18M9 6l3-3 3 3M9 18l3 3 3-3M6 9l-3 3 3 3M18 9l3 3-3 3',
  target:'M3 9V4h5m8 0h5v5m0 6v5h-5m-8 0H3v-5M8 12a4 4 0 1 0 8 0 4 4 0 1 0-8 0',
  cut:'M3 6a3 3 0 106 0 3 3 0 10-6 0M3 18a3 3 0 106 0 3 3 0 10-6 0M8 8l13 12M8 16L21 4',
  layers:'M2 8l10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5',
  swap:'M4 7h16l-4-4M20 17H4l4 4',undo:'M4 10h11a6 6 0 010 12M9 5l-5 5 5 5'
};
const IC={props:['n','s'],setup(props){return ()=>h('svg',{width:props.s||18,height:props.s||18,viewBox:'0 0 24 24',fill:['play','pause'].includes(props.n)?'currentColor':'none',stroke:'currentColor','stroke-width':1.75,'stroke-linecap':'round','stroke-linejoin':'round','aria-hidden':'true'},[h('path',{d:glyphs[props.n]})])}};
const app=createApp({
  setup(){
    const p=ref(null),ready=ref(false),modal=ref(''),error=ref(''),saving=ref(false),list=ref([]),history=ref([]);
    const mode=ref('main'),index=ref(0),pos=ref(0),running=ref(false),muted=ref(true),player=ref(null),stage=ref(null),scroller=ref(null),playError=ref(false);
    const audioMode=ref('mute'),draft=ref(null),align=ref(false);
    const files=ref({main:[],alt:[]}),drag=ref(''),newName=ref(''),newPerson=ref(''),renameId=ref(''),job=ref({}),output=ref('');
    const status={keep:'保留',skip:'跳过',replace:'替换',crop:'裁切',mosaic:'打码'}, titles={projects:'本地工程',person:'编辑人物',help:'使用指南',export:'导出重剪视频',done:'导出完成',busy:'正在处理',import:'新建剪辑工程',cuts:'切点分析',screen:'成片试映'};
    titles.sync='机位匹配';titles.bodies='人物关联';titles.audit='成片隐私复检';titles.clues='声音与文字';titles.masks='选择马赛克';
    const isDemo=computed(()=>['demo','edge','sync'].includes(p.value?.id)),path=rel=>'/media/'+p.value.id+'/'+rel;
    const demoUrl=computed(()=>({ami_es2002a:'/real.html?version=first',ami_automatic:'/real.html',
      ami_field:'/real.html?version=field',ami_mosaic:'/real.html?version=mosaic'})[p.value?.example]);
    const mainShots=computed(()=>p.value.shots.filter(s=>s.role==='main')),alternates=computed(()=>p.value.shots.filter(s=>s.role==='alt'));
    const mainStarts=computed(()=>{let t=0;return mainShots.value.map(s=>{let o=t;t+=dur(s);return o})});
    const byId=computed(()=>Object.fromEntries(p.value.shots.map(s=>[s.id,s])));
    const first=v=>p.value.shots.find(s=>s.video===v.id);
    const modeLabel=computed(()=>({main:'原片',cut:'重剪',alt:'备用'})[mode.value]);
    const name=a=>p.value.settings.labels[a.id]||a.name;
    const countPerson=id=>p.value.shots.filter(s=>s.people.includes(id)).length;
    const denied=id=>p.value.settings.blocked.includes(id);
    const masked=id=>p.value.settings.mosaic.includes(id);
    const restricted=s=>s.exclude||s.guard||!!s.hold?.length||s.people.some(denied);
    const stats=computed(()=>p.value.plan.reduce((x,c)=>{x[c.action]++;return x},{keep:0,skip:0,replace:0,crop:0,mosaic:0}));
    const maskWarnings=computed(()=>p.value.plan.filter(c=>c.mosaic_review||c.mosaic_full));
    const sequence=s=>(s.role==='alt'?alternates:mainShots).value.findIndex(x=>x.id===s.id)+1;
    const dur=s=>s.end-s.start;
    const pad=x=>String(x).padStart(2,'0');
    const fmt=t=>pad(Math.floor(t/60))+':'+pad(Math.floor(t%60));
    const exact=t=>{
      const cs=Math.round(t*100);
      return fmt(Math.floor(cs/100))+'.'+pad(cs%100)
    };
    const events=computed(()=>[...new Set(p.value.shots.map(s=>s.event).filter(Boolean))]);
    // Use the same shot boundaries as clips_for, including an early switch
    // across adjacent, verified takes. Never move the source markers.
    const cutRows=computed(()=>p.value.plan.map((s,i,plan)=>{
      if(!s.use)return [];
      if(!s.angles?.length){
        const camera=byId.value[s.use],lead=s.lead_in||0,tail=plan[i+1]?.lead_in||0;
        const shot=lead||tail?{...camera,start:camera.start-lead,end:camera.end-tail}:camera;
        return [{origin:s.id,shot,adjust:lead-tail}];
      }
      return s.angles.map(part=>{
        const camera=byId.value[part.use];
        return {origin:s.id,part:true,shot:{...camera,start:camera.start+part.start,end:camera.start+part.end,
          reviewKey:part.use+'@'+part.start}};
      });
    }));
    const edited=computed(()=>cutRows.value.flat());
    const cutDuration=i=>cutRows.value[i].reduce((t,c)=>t+dur(c.shot),0);
    const runTime=computed(()=>edited.value.reduce((t,c)=>t+dur(c.shot),0));
    const mainDuration=c=>c.part?dur(c.shot):dur(byId.value[c.origin])+c.adjust;
    const mainTime=computed(()=>edited.value.reduce((t,c)=>t+mainDuration(c),0));
    const lockedLength=computed(()=>align.value||audioMode.value==='main');
    const exportTime=computed(()=>lockedLength.value?mainTime.value:runTime.value);
    const speeds=computed(()=>edited.value.filter(c=>!c.part).map(c=>dur(c.shot)/mainDuration(c)).filter(x=>Math.abs(1-x)>.001));
    const speedRange=computed(()=>{
      if(!speeds.value.length||!lockedLength.value)return '';
      const lo=Math.min(...speeds.value).toFixed(2),hi=Math.max(...speeds.value).toFixed(2);
      return speeds.value.length+' 段变速至 '+(lo===hi?lo:lo+'–'+hi)+' 倍，建议试映检查动作'+(audioMode.value==='follow'?'和声音':'')+'。';
    });
    const hasAudio=computed(()=>edited.value.some(c=>{
      const src=byId.value[c.origin],a=audioMode.value==='main'?src:c.shot;
      return !src.mute&&!a.mute&&!a.exclude&&p.value.videos.find(v=>v.id===a.video)?.audio;
    }));
    const soundModes=[
      {id:'mute',name:'全部静音',help:'仅输出画面，移除音轨'},
      {id:'follow',name:'跟随画面',help:'采用入选镜头的声音'},
      {id:'main',name:'沿用主片声音',help:'保留主片原声与各段时长'}
    ];
    const report=computed(()=>p.value.continuity);
    const halfSeconds=t=>Math.abs(t-Math.round(t))<.0005?fmt(Math.round(t)):exact(t);
    const shotNo=id=>pad(sequence(byId.value[id]));
    // Review is an explicit, session-only note on the shots actually selected.
    // Opening a project or changing its plan invalidates earlier confirmations.
    const reviewed=ref(new Set());
    const reviewKey=shot=>shot.reviewKey||shot.id;
    const remaining=computed(()=>edited.value.filter(c=>!reviewed.value.has(reviewKey(c.shot))));
    function markReview(){
      const shot=current.value;
      if(!shot||mode.value!=='cut'||saving.value)return;
      pause();
      const key=reviewKey(shot);
      if(reviewed.value.has(key))reviewed.value.delete(key);
      else reviewed.value.add(key);
    }
    function pendingReview(){
      if(!remaining.value.length)return;
      const from=mode.value==='cut'?index.value+1:0;
      const entry=edited.value.slice(from).find(c=>!reviewed.value.has(reviewKey(c.shot)))||remaining.value[0];
      close();mode.value='cut';index.value=edited.value.indexOf(entry);load(0);
    }
    function nextMask(){
      const maskedShots=p.value.plan.filter(c=>c.action==='mosaic');
      const i=maskedShots.findIndex(c=>c.id===inspect.value.id);
      const target=maskedShots[i+1]||maskedShots[0];
      if(target)selectShot(target.id,'cut');
    }
    const playlist=computed(()=>{
      if(!p.value)return [];
      if(mode.value==='cut')return edited.value;
      return (mode.value==='alt'?alternates:mainShots).value.map(shot=>({origin:shot.id,shot}));
    });
    const current=computed(()=>playlist.value[index.value]?.shot);
    const traces=ref(null),showTracks=ref(false);
    const traceKey=computed(()=>showTracks.value&&mode.value!=='cut'&&current.value?.has_positions
      ?'projects/'+p.value.id+'/shots/'+current.value.id+'/positions':'');
    let seq=0;
    watch(traceKey,async key=>{
      const req=++seq;traces.value=null;
      if(!key)return;
      try{const result=await api(key);if(req===seq)traces.value=result}
      catch(e){if(req===seq)tell(e)}
    });
    const overlays=computed(()=>{
      const data=traces.value,t=pos.value;
      if(!traceKey.value||!data)return [];
      const boxes=[];
      const active=new Set();
      const paths=(current.value.bodies||[]).map(b=>({id:b.owner,key:b.id,body:true,...data.bodies?.[b.id]}));
      for(const [id,points] of Object.entries(data.tracks))paths.push({id,key:id,points,support:data.support?.[id],observed:data.observed?.[id]});
      for(const path of paths){
        const {id,points,support:runs}=path;
        if(!points?.length||active.has(id)||!current.value.people.includes(id))continue;
        const run=runs?.find(([a,b])=>t>=a&&(b==null||t<b));
        if(runs&&!run)continue;
        let i=points.findIndex(row=>row[0]>t);
        if(i===0)continue;
        const a=points[i<0?points.length-1:i-1],b=points[i]||a;
        const gap=b[0]-a[0];
        const interpolate=gap>0 && gap<=(data.tracking ? .22:.62) && (run?.[1]==null||b[0]<run[1]);
        if(!interpolate&&t-a[0]>(data.tracking ? .14:.60))continue;
        const fraction=interpolate?(t-a[0])/gap:0;
        const coord=j=>(100*(a[j]+fraction*(b[j]-a[j])))+'%';
        const direct=path.observed?.some(x=>Math.abs(x-t)<.035);
        active.add(id);
        const kind=isDemo.value?'标注':(path.body?'全身':'人脸')+(direct?'检测':'跟踪');
        boxes.push({id,label:personLabel(id),kind,body:path.body,key:path.key,
          style:{left:coord(1),top:coord(2),width:coord(3),height:coord(4)}});
      }
      return boxes;
    });
    const tracks=computed(()=>p.value?.shots.flatMap(s=>(s.bodies||[]).map(b=>({...b,shot:s})))||[]);
    const trackMap=computed(()=>Object.fromEntries(tracks.value.map(b=>[b.id,b])));
    const held=computed(()=>new Set(p.value?.shots.flatMap(s=>s.hold||[])));
    const reviewTracks=computed(()=>tracks.value.filter(b=>b.method==='review'&&!b.manual));
    const across=computed(()=>tracks.value.filter(b=>b.cross&&b.owner===trackMap.value[b.reference]?.owner).length);
    const bodyKey=ref(''),assignTo=ref(''),filterBody=ref('all');
    const body=computed(()=>trackMap.value[bodyKey.value]);
    const choiceKey=ref('');
    const bodyChoices=computed(()=>{
      const b=body.value;
      if(!b?.choices?.length)return [];
      const skipped=p.value.settings.dismissed?.[b.id]||[];
      return b.choices.filter(c=>!skipped.includes(c.reference))
    });
    const choice=computed(()=>bodyChoices.value.find(c=>c.reference===choiceKey.value)||bodyChoices.value[0]);
    const reference=computed(()=>trackMap.value[choice.value?.reference||body.value?.reference]);
    const uniformTracks=computed(()=>tracks.value.filter(b=>b.uniform));
    async function rejectChoice(){
      if(bodyChoices.value.length<2){await bindBody(body.value.owner);return}
      const id=body.value.id, refId=choice.value.reference;
      await update(state=>{(state.dismissed[id]??=[]).push(refId)});
      chooseBody(trackMap.value[id])
    }
    const personLabel=id=>{const a=p.value.people.find(a=>a.id===id);return a?name(a):'未标记'};
    const trackKind=b=>b.manual?'已人工核对':({body:'外观匹配',face:'人脸定位',joint:'人脸与全身吻合',new:'独立轨迹',review:'待核对'})[b.method];
    // Keep uncertain tracks visible. Prioritize only sources actually used
    // in the current cut, including alternate angles, for the first review.
    const hitReviews=computed(()=>{
      const used=new Set(p.value?.plan.flatMap(c=>c.angles?.map(a=>a.use)??[c.use]).filter(Boolean));
      return reviewTracks.value.filter(b=>used.has(b.shot.id))
    });
    const visibleBodies=computed(()=>filterBody.value==='used'?hitReviews.value:filterBody.value==='review'?reviewTracks.value:
      filterBody.value==='cross'?tracks.value.filter(b=>b.cross):filterBody.value==='uniform'?uniformTracks.value:tracks.value);
    function chooseBody(b){
      bodyKey.value=b?.id||'';
      choiceKey.value=b?.choices?.find(c=>denied(trackMap.value[c.reference]?.owner)&&!p.value.settings.dismissed?.[b.id]?.includes(c.reference))?.reference||'';
      assignTo.value=b?.owner||''
    }
    function showBodies(id){
      pause();modal.value='bodies';filterBody.value='all';
      if(!id&&hitReviews.value.length&&p.value.settings.blocked.length){
        filterBody.value='used';chooseBody(hitReviews.value[0]);return
      }
      chooseBody(trackMap.value[id]||trackMap.value[[...held.value][0]]||
        reviewTracks.value.find(b=>b.cross)||tracks.value.find(b=>b.cross)||reviewTracks.value[0]||tracks.value[0])
    }
    function locate(b){
      close();showTracks.value=true;selectShot(b.shot.id,b.shot.role);load(b.time)
    }
    function selectFilter(type){
      filterBody.value=type;
      if(!visibleBodies.value.includes(body.value))chooseBody(visibleBodies.value[0])
    }
    async function bindBody(pid){
      const b=body.value, s=b.shot, owner=b.owner;
      const next=visibleBodies.value.find(other=>other.id!==b.id)?.id;
      const ok=await update(state=>{
        if(pid==='new'){
          pid='m'+Date.now();state.labels[pid]='独立人物 '+(p.value.people.length+1)
        }
        delete state.dismissed[b.id];
        if(pid==='reset'){delete state.bindings[b.id];pid=b.person}
        else state.bindings[b.id]=pid;
        // Preserve an existing restriction when separating or joining tracks.
        if(state.blocked.includes(owner)&&!state.blocked.includes(pid)){
          state.blocked.push(pid);
          if(state.mosaic.includes(owner)){
            state.mosaic.push(pid);
            if(state.mosaic_styles?.[owner])state.mosaic_styles[pid]={...state.mosaic_styles[owner],sizes:{},offsets:{},retracks:{}};
          }
        }
        if(pid!==owner&&state.edits[s.id]?.people){
          const other=s.bodies.some(t=>t.id!==b.id&&t.owner===owner)||s.face_people.includes(owner);
          state.edits[s.id].people=[...new Set([...s.people.filter(i=>i!==owner||other),pid])]
        }
      });
      if(!ok)return;
      if(!visibleBodies.value.length)filterBody.value='all';
      chooseBody(visibleBodies.value.find(t=>t.id===b.id)||trackMap.value[next]||tracks.value[0])
    }
    // Predict exactly the same temporary restrictions as the local planner
    // when a binding changes. Discard only invalid manual shot choices.
    const riskFor=(shot,edit,id)=>!edit?.cleared?.includes(id)&&
      (shot.distant_group||shot.return_risks?.includes(id)||Object.hasOwn(shot.portrait_matches||{},id));
    function futurePeople(state){
      const heldIds=new Map(), bindings=state.bindings||{};
      function hold(owner,id){
        if(!heldIds.has(owner))heldIds.set(owner,new Set());
        heldIds.get(owner).add(id);
      }
      for(const b of tracks.value){
        if(b.method!=='review'||bindings[b.id])continue;
        const options=b.choices?.filter(c=>!state.dismissed?.[b.id]?.includes(c.reference));
        const possible=options?.length?options.flatMap(c=>[c.candidate,bindings[c.reference]||trackMap.value[c.reference]?.person]):
          [...b.possible,bindings[b.reference]||trackMap.value[b.reference]?.person];
        for(const id of possible){
          if(state.blocked.includes(id))hold(b.person,id);
          if(state.blocked.includes(b.person))hold(id,b.person);
        }
      }
      return key=>{
        const shot=byId.value[key],edit=state.edits[key]||{};
        const people=edit.people||(shot.bodies?.length?[...new Set([...shot.face_people,...shot.bodies.map(b=>bindings[b.id]||b.person)])]:shot.people);
        const direct=state.blocked.filter(i=>people.includes(i));
        const guards=(state.mosaic.length||!direct.length)?state.blocked.filter(i=>!people.includes(i)&&
          (riskFor(shot,edit,i)||(state.mosaic.includes(i)&&!edit.people&&!edit.cleared?.includes(i)&&
           people.includes(shot.mask_links?.[i]?.target)))):[];
        const held=people.flatMap(i=>[...(heldIds.get(i)||[])]);
        return {...shot,...edit,people,guard:!!guards.length,hold:!!held.length,targets:[...direct,...guards,...held]}
      }
    }
    const pairs=computed(()=>alternates.value.filter(s=>s.paired));
    const linked=s=>s.event===s.auto_event&&byId.value[s.paired]?.event===s.event;
    const linkCount=computed(()=>new Set(pairs.value.filter(linked).map(s=>s.paired)).size);
    const syncMethods={audio:'共同声音',visual:'画面变化',both:'声音与画面',local:'局部画面',anchors:'多段时间差',none:'待手动确认'};
    const camera=id=>p.value.videos.find(v=>v.id===id);
    const lagText=t=>t==null?'':(t>0?'+':'')+Number(t.toFixed(3))+' 秒';
    const pairId=ref(''),pairPos=ref(0),leftCam=ref(null),rightCam=ref(null),comparing=ref(false);
    const pair=computed(()=>byId.value[pairId.value]);
    const pairMain=computed(()=>byId.value[pair.value?.paired]);
    const pairLength=computed(()=>pair.value?Math.min(dur(pair.value),dur(pairMain.value)):0);
    let compareFrame;
    function stopCompare(){
      comparing.value=false;cancelAnimationFrame(compareFrame);
      leftCam.value?.pause();rightCam.value?.pause()
    }
    function scrubPair(t){
      stopCompare();pairPos.value=Math.max(0,Math.min(t,pairLength.value-.045));
      if(leftCam.value)leftCam.value.currentTime=pairMain.value.start+pairPos.value;
      if(rightCam.value)rightCam.value.currentTime=pair.value.start+pairPos.value;
    }
    function startCompare(){
      if(comparing.value){stopCompare();return}
      if(pairPos.value>=pairLength.value-.08)scrubPair(0);
      const a=leftCam.value,b=rightCam.value;
      comparing.value=true;
      function advanceBoth(){
        if(!comparing.value||modal.value!=='sync')return;
        pairPos.value=Math.max(0,a.currentTime-pairMain.value.start);
        if(pairPos.value>=pairLength.value-.045||a.ended||b.ended){scrubPair(pairLength.value-.05);return}
        if(!b.seeking&&Math.abs(b.currentTime-pair.value.start-pairPos.value)>.08)b.currentTime=pair.value.start+pairPos.value;
        compareFrame=requestAnimationFrame(advanceBoth)
      }
      Promise.all([a.play(),b.play()]).then(advanceBoth).catch(e=>{
        if(e.name!=='AbortError'){stopCompare();tell('请等待两路画面加载后重试')}
      })
    }
    function choosePair(s){
      stopCompare();pairId.value=s?.id||'';pairPos.value=0;
      if(s)nextTick(()=>scrubPair(0))
    }
    function showSync(){
      pause();modal.value='sync';
      choosePair(pairs.value.find(s=>s.id===inspect.value.id||s.paired===inspect.value.id)
        ||pairs.value.find(s=>p.value.plan.some(c=>c.use===s.id))||pairs.value[0])
    }
    function togglePair(){
      stopCompare();
      const s=pair.value;
      update(state=>{state.edits[s.id]={...state.edits[s.id],event:linked(s)?'':s.auto_event}})
    }
    function editPair(){
      const id=pair.value.id;close();selectShot(id,'alt')
    }
    const inspect=computed(()=>p.value&&(byId.value[playlist.value[index.value]?.origin]||mainShots.value[0]));
    const decision=computed(()=>p.value.plan.find(c=>c.id===inspect.value?.id));
    function sourceAt(shot,t){
      const time=shot.start+Math.min(t,dur(shot)-.000001);
      const take=byId.value[shot.id],lead=byId.value[decision.value?.lead_shot];
      const source=lead&&time+1e-6<take.start?lead:take;
      return {shot,source,at:Math.max(0,time-source.start)};
    }
    const reviewSource=computed(()=>mode.value==='cut'&&current.value?sourceAt(current.value,pos.value):null);
    const replacements=computed(()=>{
      const row=decision.value;
      if(!row||(row.action!=='replace'&&!row.mosaic_replacement))return [];
      if(reviewSource.value)return [reviewSource.value];
      return cutRows.value[p.value.plan.indexOf(row)].map(c=>sourceAt(c.shot,0));
    });
    function openSource(item){selectShot(item.source.id,item.source.role,item.at)}
    const activeCrop=computed(()=>mode.value==='cut'&&current.value?decision.value?.crop:null);
    const autoMaskHere=computed(()=>inspect.value&&!inspect.value.exclude&&(
      inspect.value.people.some(masked)||inspect.value.guard_ids?.some(masked)||
      Object.values(inspect.value.hold_ids||{}).flat().some(masked)));
    const sourceRatio=computed(()=>{
      const vid=usingReel.value?edited.value[0]?.shot.video:current.value?.video;
      const v=p.value?.videos.find(v=>v.id===vid);
      return v?v.width/v.height:16/9;
    });
    function cropStyle(crop,t){
      if(!crop)return {};
      const pts=crop.points;
      let i=1;
      while(i<pts.length-1&&pts[i][0]<t)i++;
      const a=pts[i-1],b=pts[i],mix=Math.max(0,Math.min(1,(t-a[0])/(b[0]-a[0])));
      const coord=k=>-100*(a[k]+(b[k]-a[k])*mix);
      return {transformOrigin:'top left',transform:'scale('+(1/crop.size)+') translate('+coord(1)+'%,'+coord(2)+'%)'};
    }
    function analyzeCuts(){pause();modal.value='cuts'}
    function watchCut(c){
      close();mode.value='cut';index.value=0;
      seek(Math.max(0,c.time-.85));resume();
    }
    const total=computed(()=>playlist.value.reduce((n,c)=>n+dur(c.shot),0));
    const offset=computed(()=>playlist.value.slice(0,index.value).reduce((n,c)=>n+dur(c.shot),0));
    const elapsed=computed(()=>Math.min(total.value,offset.value+pos.value));
    let timeout;
    function tell(e){error.value=e.message||String(e);clearTimeout(timeout);timeout=setTimeout(()=>error.value='',6500)}
    async function api(url,body){
      const form=body instanceof FormData;
      let options=body===undefined?{}:{method:'POST',headers:{'X-ReCut':'1',...(!form?{'Content-Type':'application/json'}:{})},body:form?body:JSON.stringify(body)};
      let r=await fetch('/api/'+url,options);
      let v=await r.json().catch(()=>null);
      if(!r.ok)throw Error(typeof v?.detail==='string'?v.detail:'操作失败，请检查文件格式及本地服务');
      return v;
    }
    // A continuous proxy uses one media clock and one audio decoder across cuts.
    // While the job runs, keep the existing per-shot player responsive.
    const reel=ref(null),usingReel=ref(false),preparing=ref(false),showOther=ref(false);
    // Keep the raw proxy behind an opaque canvas throughout a masked edit,
    // including seeks, adjacent unmasked shots and the switch to a baked reel.
    // Never composite an unprotected intermediate frame on the visible canvas.
    const maskCanvas=ref(null);
    const protectedPreview=computed(()=>mode.value==='cut'&&!!current.value&&stats.value.mosaic>0);
    const maskWidth=computed(()=>decision.value?.mosaic?.reduce((max,path)=>
      path.reduce((m,key)=>Math.max(m,key[3]),max),0));
    function maskRect(keys,t,w,h){
      if(!keys?.length)return;
      let low=0,high=keys.length-1;
      while(high-low>1){
        const mid=(low+high)>>1;
        if(keys[mid][0]<t)low=mid;else high=mid;
      }
      const a=keys[low],b=keys[high];
      const fraction=a===b?0:Math.max(0,Math.min(1,(t-a[0])/(b[0]-a[0])));
      const at=i=>a[i]+(b[i]-a[i])*fraction;
      const x=2*Math.floor(at(1)*w/2+1e-9),y=2*Math.floor(at(2)*h/2+1e-9);
      const dx=2*Math.ceil((at(1)+at(3))*w/2-1e-9)-x,dy=2*Math.ceil((at(2)+at(4))*h/2-1e-9)-y;
      if(dx>0&&dy>0&&Number.isFinite(x+y+dx+dy))return [x,y,dx,dy];
    }
    watch(maskCanvas,(canvas,_,cleanup)=>{
      if(!canvas)return;
      const video=player.value,ctx=canvas.getContext('2d',{alpha:false});
      const painter=createMaskPainter(()=>{if(canvas===maskCanvas.value)redraw()});
      function paint(t){
        if(!protectedPreview.value||video.seeking||video.readyState<2)return;
        const shot=current.value,c=decision.value,baked=usingReel.value;
        const url=baked?reel.value?.url:path(camera(shot.video).proxy);
        if(!url||video.currentSrc!==new URL(url,location.href).href)return;
        // A frame callback may precede the timeline tick at a cut. Hold the
        // previous protected image until the new shot and frame agree.
        if(!baked&&(c?.use!==shot.id||t+1e-6<shot.start||t+1e-6>=shot.end))return;
        const w=video.videoWidth,h=video.videoHeight;
        if(!w||!h)return;
        if(canvas.width!==w)canvas.width=w;
        if(canvas.height!==h)canvas.height=h;
        if(baked||c.action!=='mosaic'){ctx.drawImage(video,0,0);return}
        if(!c.mosaic?.length||!maskWidth.value)return;
        const at=maskMotion.round(t-shot.start);
        const rects=c.mosaic.map(keys=>maskRect(keys,at,w,h));
        if(rects.some(r=>!r))return;
        const specs=c.mosaic.map((_,i)=>p.value.settings.mosaic_styles?.[c.mosaic_owners?.[i]]||{});
        const widths=c.mosaic_widths?.map(profile=>maskMotion.widthAt(profile,at)*w);
        const hidden=c.mosaic_absent?.map(ranges=>!!maskMotion.awayAt(ranges,at));
        painter(canvas,video,rects,specs,widths||maskWidth.value*w,p.value.id,hidden);
      }
      const redraw=()=>paint(video.currentTime);
      const frameClock=!!video.requestVideoFrameCallback;
      let handle;
      function tick(_,meta){
        paint(meta?.mediaTime??video.currentTime);
        handle=frameClock?video.requestVideoFrameCallback(tick):requestAnimationFrame(tick);
      }
      video.addEventListener('loadeddata',redraw);
      video.addEventListener('seeked',redraw);
      tick();
      cleanup(()=>{
        painter.clear();
        video.removeEventListener('loadeddata',redraw);
        video.removeEventListener('seeked',redraw);
        if(frameClock)video.cancelVideoFrameCallback(handle);else cancelAnimationFrame(handle);
      })
    },{flush:'post'});
    const distant=computed(()=>{
      const unresolved=new Set(reviewTracks.value.map(t=>t.owner));
      const confirmed=new Set(tracks.value.filter(t=>t.method!=='review'||t.manual).map(t=>t.owner));
      return p.value?.people.filter(a=>a.secondary||a.distant||a.fleeting||
        (a.id.startsWith('b')&&unresolved.has(a.id)&&!confirmed.has(a.id)))||[]
    });
    const cast=computed(()=>p.value?.people.filter(a=>!distant.value.includes(a)||showOther.value||denied(a.id))||[]);
    const editKey=computed(()=>p.value?p.value.id+'/'+p.value.rev:'');
    const waiting=new Map();
    async function prepareReel(){
      if(mode.value!=='cut'||!runTime.value||!p.value||saving.value)return;
      const key=editKey.value;
      if(reel.value?.key===key||waiting.has(key))return;
      if(!stats.value.replace&&!stats.value.skip&&!stats.value.crop&&!stats.value.mosaic)return;
      const doc=p.value;
      preparing.value=true;waiting.set(key,true);
      try{
        const {job}=await api('projects/'+doc.id+'/playback',{rev:doc.rev});
        let result;
        do{
          if(editKey.value!==key)return;
          result=await api('jobs/'+job);
          if(result.state==='busy')await new Promise(r=>setTimeout(r,550));
        }while(result.state==='busy');
        if(result.stale||editKey.value!==key)return;
        if(!result.url)throw Error('连续预览未生成，仍可分段查看');
        reel.value={key,url:result.url};
        if(mode.value==='cut'&&!running.value&&player.value?.paused)load(pos.value)
      }catch(e){if(editKey.value===key&&mode.value==='cut')tell(e)}
      finally{waiting.delete(key);if(editKey.value===key)preparing.value=false}
    }
    watch(editKey,()=>{
      reel.value=null;usingReel.value=false;preparing.value=false;
      const canvas=maskCanvas.value;
      // A previous revision may have left a newly restricted person visible.
      if(canvas)canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
    },{flush:'sync'});
    watch([mode,editKey,saving],()=>{if(mode.value==='cut')prepareReel()},{flush:'post'});
    function clockPosition(t){
      let i=0;
      while(i<playlist.value.length-1&&t+1e-6>=dur(playlist.value[i].shot)){
        t-=dur(playlist.value[i].shot);i++
      }
      index.value=i;pos.value=Math.max(0,Math.min(t,dur(current.value)))
    }
    let token=0,timer;
    function pause(){running.value=false;clearInterval(timer);player.value?.pause()}
    function playbackError(){
      if(usingReel.value){pause();reel.value=null;load(pos.value);tell('连续预览不可用，已切回逐段预览');return}
      if(player.value?.getAttribute('src')){pause();playError.value=true}
    }
    async function resume(){
      const serial=token,el=player.value;
      if(!el||!current.value)return;
      try{
        await el.play();if(serial!==token)return;
        running.value=true;clearInterval(timer);
        timer=setInterval(()=>{
          const s=current.value;if(!s||el.seeking)return;
          if(usingReel.value){clockPosition(el.currentTime);return}
          pos.value=Math.max(0,el.currentTime-s.start);
          const following=playlist.value[index.value+1]?.shot;
          const contiguous=following?.video===s.video&&Math.abs(following.start-s.end)<.001;
          // Leave a short guard only at discontinuous cuts in proxy playback.
          const guard=mode.value==='cut'&&!contiguous?Math.min(.04,dur(s)/4):0;
          if(el.currentTime>=s.end-guard)advance();
        },16);
      }catch(e){if(e.name!=='AbortError'&&serial===token) tell('浏览器无法播放，请用 Edge 或 Chrome 打开')}
    }
    function load(at=0,autoplay=false){
      pause();token++;playError.value=false;
      const el=player.value,s=current.value;
      if(!s||!el){pos.value=0;return}
      usingReel.value=mode.value==='cut'&&reel.value?.key===editKey.value;
      const src=usingReel.value?reel.value.url:path(p.value.videos.find(v=>v.id===s.video).proxy);
      pos.value=Math.max(0,Math.min(at,dur(s)-.01));
      if(el.getAttribute('src')!==src)el.setAttribute('src',src);
      // Keep a seek to a mask switch inside the new frame after browser time truncation.
      const inside=mode.value==='cut'&&(decision.value?.mosaic_retracked||decision.value?.mosaic_absent) ? .00005 : 0;
      el.currentTime=(usingReel.value?offset.value:s.start)+pos.value+inside;
      if(autoplay)resume();
      if(mode.value!=='alt')nextTick(()=>{
        const rail=scroller.value,cell=rail?.querySelectorAll('.column')[sequence(inspect.value)-1];
        if(cell&&rail){const x=cell.getBoundingClientRect(),r=rail.getBoundingClientRect();
          if(x.right>r.right+1)rail.scrollLeft+=x.right-r.right;
          else if(x.left<r.left-1)rail.scrollLeft-=r.left-x.left}
      });
    }
    function advance(){
      if(!running.value)return;
      if(usingReel.value){pause();clockPosition(total.value);return}
      if(index.value+1>=playlist.value.length){
        pause();const s=current.value;
        if(player.value.currentTime>=s.end&&!player.value.ended)player.value.currentTime=Math.max(s.start,s.end-.05);
        pos.value=dur(s);return
      }
      const old=current.value;index.value++;
      const s=current.value;
      if(old.video===s.video&&Math.abs(old.end-s.start)<.001&&!player.value.ended){pos.value=0;return}
      load(0,true);
    }
    function play(){
      if(running.value){pause();return}
      if(!current.value)return;
      if(elapsed.value>=total.value-.025){index.value=0;load(0,true)}
      else if(mode.value==='cut'&&!usingReel.value&&reel.value?.key===editKey.value)load(pos.value,true);
      else resume();
    }
    function seek(t){let i=0;while(i<playlist.value.length-1&&t+1e-6>=dur(playlist.value[i].shot)){t-=dur(playlist.value[i++].shot)}index.value=i;load(t,running.value)}
    function selectShot(id,m,at=0){mode.value=m;const k=playlist.value.findIndex(c=>c.origin===id);index.value=Math.max(0,k);load(at)}
    function pickFile(v){selectShot(first(v).id,v.role)}
    function changeMode(m){const old=playlist.value[index.value]?.origin;selectShot(old,m)}
    function next(){if(index.value<playlist.value.length-1){index.value++;load()}}
    function prev(){index.value=Math.max(0,index.value-1);load()}
    function fullscreen(){if(document.fullscreenElement)document.exitFullscreen();else if(stage.value)stage.value.requestFullscreen().catch(()=>tell('浏览器不支持全屏'))}
    function findPerson(id){
      const all=p.value.shots.filter(s=>s.people.includes(id));
      if(!all.length){tell('请在镜头设置里标记此人');return}
      const i=all.findIndex(s=>s.id===inspect.value.id);
      const s=all[(i+1)%all.length];selectShot(s.id,s.role)
    }
    async function library(){pause();try{list.value=await api('projects');modal.value='projects'}catch(e){tell(e)}}
    async function openProject(id){
      if(saving.value)return;
      pause();
      try{
        const doc=await api('projects/'+id);
        const intro=doc.example==='ami_mosaic'&&firstMask(doc.plan.filter(c=>c.action==='mosaic'));
        mode.value=intro?'cut':'main';
        index.value=intro?doc.plan.filter(c=>c.use).indexOf(intro):0;
        p.value=doc;history.value=[];reviewed.value.clear();modal.value='';muted.value=true;
        doc.settings.clues??={};doc.settings.keywords??=[];doc.settings.mosaic??=[];doc.settings.mosaic_styles??={};
        doc.settings.bindings??={};doc.settings.dismissed??={};showTracks.value=doc.id==='sync'||!!doc.body_analysis;pairId.value='';bodyKey.value='';
        lastCheck.value=null;draft.value=null;showOther.value=false;restoreCheck(id,doc.rev);
        await nextTick();load()
      }catch(e){tell(e)}
    }
    function close(){if(modal.value==='masks'&&saving.value)return;if(modal.value==='sync')stopCompare();if(modal.value!=='busy')modal.value=''}
    function begin(){pause();modal.value='import';files.value={main:[],alt:[]};newName.value=''}
    function addFiles(role,fs){drag.value='';files.value[role].push(...Array.from(fs))}
    async function processJob(url,body){
      error.value='';modal.value='busy';job.value={fraction:0,message:'准备素材…'};
      try{
        const {job:id}=await api(url,body);
        do{
          await new Promise(r=>setTimeout(r,420));
          job.value=await api('jobs/'+id);
        }while(job.value.state==='busy');
        if(job.value.state!=='done')throw Error(job.value.message);
        return job.value;
      }catch(e){modal.value=url==='import'?'import':'export';tell(e)}
    }
    async function importAll(){
      const form=new FormData();
      if([...files.value.main,...files.value.alt].reduce((n,f)=>n+f.size,0)>=2*1024**3){tell('单次素材总量请小于 2 GB');return}
      for(const role of ['main','alt'])for(const f of files.value[role])form.append(role,f);
      form.append('title',newName.value);
      const result=await processJob('import',form);
      if(result){modal.value='';await openProject(result.pid)}
    }
    const lastCheck=ref(null),auditPlayer=ref(null),selectedFinding=ref(0),auditTime=ref(0),ack=ref(false),checkedAlerts=ref(new Set());
    const inspection=computed(()=>lastCheck.value?.audit);
    const selectedRisk=computed(()=>inspection.value?.events.find(e=>e.id===selectedFinding.value));
    const statusNames={findings:'有疑似隐私风险',limited:'部分线索未能比对',incomplete:'复检未完成',
      no_match:'未检出已知风险',illustration:'动画需人工检查',no_targets:'未设置受限人物'};
    const timelineRisks=computed(()=>new Map(inspection.value?.events.flatMap(e=>(e.origins||[e.origin]).map(id=>[id,e]))||[]));
    const kindLabel={face:'人脸',body:'全身',voice:'声音',text:'文字'};
    const riskLabel=e=>(e.pid?personLabel(e.pid):'全片')+' · '+kindLabel[e.kind];
    const protectIds=ref(new Set()),playUntil=ref(null),intervals=ref({});
    const voiceRange=computed(()=>intervals.value[selectedRisk.value?.id]);
    function resetRange(e){
      intervals.value[e.id]={id:e.id,start:e.start,end:e.end}
    }
    function validRange(x){
      const original=inspection.value.events.find(e=>e.id===x.id);
      return Number.isFinite(x.start)&&Number.isFinite(x.end)&&x.start>=0&&x.start<x.end&&
        x.end<=inspection.value.duration&&x.start<original.end&&x.end>original.start
    }
    const actionable=computed(()=>inspection.value?.events.filter(e=>['text','voice'].includes(e.kind))||[]);
    const selection=computed(()=>actionable.value.filter(e=>protectIds.value.has(e.id)));
    function displayInterval(e){
      const trim=intervals.value[e.id];
      if(!trim||(trim.start===e.start&&trim.end===e.end))return exact(e.start)+' – '+exact(e.end);
      return validRange(trim)?'已调整 · '+exact(trim.start)+' – '+exact(trim.end):'请核对调整时段'
    }
    function toggleProtect(id){
      if(protectIds.value.has(id))protectIds.value.delete(id);
      else protectIds.value.add(id);
      ack.value=false
    }
    function selectActions(){
      protectIds.value=protectIds.value.size===actionable.value.length?new Set():new Set(actionable.value.map(e=>e.id));
      ack.value=false
    }
    function auditTick(event){
      const v=event.target;auditTime.value=v.currentTime;
      if(playUntil.value!=null&&v.currentTime>=playUntil.value){v.pause();playUntil.value=null}
    }
    function revisit(item){
      pickRisk(null);
      if(item.kind==='voice')listenRisk(item);
      else if(auditPlayer.value)auditPlayer.value.currentTime=item.at
    }
    async function listenRisk(item){
      const e=item||voiceRange.value||selectedRisk.value,v=auditPlayer.value;
      if(!item&&voiceRange.value&&!validRange(e))return tell('请核对声音时段。');
      if(!e||!v)return;
      v.currentTime=Math.max(0,e.start-.25);playUntil.value=e.end+.25;
      try{await v.play()}catch{tell('无法试听，请使用播放器核对。')}
    }
    async function applyProtection(){
      if(!protectIds.value.size)return;
      const trims=selection.value.filter(e=>e.kind==='voice').map(e=>intervals.value[e.id]);
      if(!trims.every(validRange))return tell('静音范围须与原提示重叠，并在成片时长内。');
      auditPlayer.value?.pause();
      const result=await processJob('projects/'+p.value.id+'/protect',{
        rev:p.value.rev,report:lastCheck.value.report,selected:[...protectIds.value],intervals:trims
      });
      if(result)showResult(result);
      else openCheck(selectedRisk.value)
    }
    const evidenceStyle=computed(()=>{
      const e=selectedRisk.value;
      const t=auditTime.value;
      if(!e?.box||(e.kind==='text'?t<e.start||t>=e.end:Math.abs(e.at-t)>.0168))return null;
      const [x,y,w,h]=e.box;
      return {left:100*x+'%',top:100*y+'%',width:100*w+'%',height:100*h+'%'}
    });
    const mayPublish=computed(()=>!protectIds.value.size&&(!inspection.value?.requires_review||(ack.value&&
      inspection.value.events.every(e=>checkedAlerts.value.has(e.id)))));
    async function restoreCheck(id,rev){
      try{
        const result=await api('projects/'+id+'/privacy');
        if(result&&p.value?.id===id&&p.value.rev===rev&&!lastCheck.value)lastCheck.value=result
      }catch(e){if(p.value?.id===id)tell(e)}
    }
    function pickRisk(e){
      playUntil.value=null;selectedFinding.value=e?.id||0;
      const player=auditPlayer.value;
      if(!player)return;
      player.pause();player.currentTime=e?.at||0;auditTime.value=player.currentTime
    }
    function openCheck(e){
      if(!inspection.value)return;
      pause();selectedFinding.value=e?.id||inspection.value.events[0]?.id||0;
      checkedAlerts.value=new Set(lastCheck.value.reviewed);ack.value=false;protectIds.value=new Set();playUntil.value=null;
      intervals.value={};
      for(const item of actionable.value)if(item.kind==='voice')resetRange(item);
      auditTime.value=0;modal.value='audit';
      nextTick(()=>{if(auditPlayer.value?.readyState)pickRisk(selectedRisk.value)})
    }
    function reviewRisk(){
      const e=selectedRisk.value;
      if(!e)return;
      if(checkedAlerts.value.has(e.id)){checkedAlerts.value.delete(e.id);ack.value=false;return}
      checkedAlerts.value.add(e.id);
      const next=inspection.value.events.find(r=>!checkedAlerts.value.has(r.id));
      if(next)pickRisk(next)
    }
    function fixRisk(){
      const e=selectedRisk.value,s=byId.value[e.shot];
      close();showTracks.value=true;selectShot(s.id,s.role);load(e.source_pos)
    }
    function showResult(result){
      lastCheck.value=result;draft.value=result.draft?result:null;
      checkedAlerts.value=new Set(result.reviewed);ack.value=false;protectIds.value=new Set();
      if(result.filename){output.value=result.filename;modal.value='done'}
      else if(result.audit.requires_review)openCheck();
      else modal.value='screen'
    }
    async function rescan(){
      const r=await processJob('projects/'+p.value.id+'/privacy',{rev:p.value.rev,filename:lastCheck.value.filename});
      if(r){lastCheck.value=r;openCheck()}
    }
    function askExport(){
      pause();
      // Only the untouched demonstration has a pre-redacted mix.
      audioMode.value=p.value?.rev===(p.value?.screen_revision||1)?({ami_automatic:'follow',ami_field:'main'}[p.value.example]||'mute'):'mute';
      align.value=false;draft.value=null;modal.value='export'
    }
    async function render(preview=false,accept=false){
      const pending=accept?lastCheck.value:null;
      if(accept&&(!pending?.draft||!mayPublish.value))return;
      const mode=pending?.mode||audioMode.value;
      const result=await processJob('projects/'+p.value.id+'/export',{rev:p.value.rev,audio_mode:mode,
        mute:mode==='mute',align:pending?.align??lockedLength.value,preview,draft:pending?.draft||null,
        approve:accept&&ack.value,reviewed:accept?[...checkedAlerts.value]:[]});
      if(result)showResult(result)
    }
    function rename(person){pause();renameId.value=person?.id||'';newPerson.value=person?name(person):'';modal.value='person'}
    function storePerson(){
      if(!newPerson.value.trim())return;
      const id=renameId.value||'m'+Date.now();
      update(s=>s.labels[id]=newPerson.value.trim());close();
    }
    function cleanPins(state){
      const blocked=s=>s.exclude||s.hold||s.guard||s.people.some(i=>state.blocked.includes(i));
      const shot=futurePeople(state);
      for(const [key,val] of Object.entries(state.overrides)){
        const src=shot(key);
        if(val==='crop'){
          const old=byId.value[key],prior=old.people.filter(denied),now=src.people.filter(i=>state.blocked.includes(i));
          if(src.exclude||src.hold||src.guard||!now.length||prior.join()!==now.join()||src.people.join()!==old.people.join()||
             old.bodies?.some(b=>(state.bindings[b.id]||b.person)!==b.owner))delete state.overrides[key];
          continue;
        }
        const alt=val==='skip'?null:shot(val);
        const maskedAlt=alt&&!alt.exclude&&alt.targets.length&&alt.targets.every(i=>state.mosaic.includes(i));
        if(!blocked(src)||(alt&&((blocked(alt)&&!maskedAlt)||!src.event||src.event!==alt.event)))delete state.overrides[key];
      }
    }
    async function update(fn,undoing=false){
      if(saving.value)return;
      pause();
      const shotId=inspect.value.id,old=p.value.settings,settings=JSON.parse(JSON.stringify(old));
      fn(settings);if(!undoing)cleanPins(settings);
      saving.value=true;
      try{
        const doc=await api('projects/'+p.value.id+'/plan',{...settings,rev:p.value.rev});
        if(!undoing){history.value.push(old);if(history.value.length>40)history.value.shift()}
        else history.value.pop();
        reviewed.value.clear();lastCheck.value=null;draft.value=null;p.value=doc;await nextTick();
        if(mode.value==='cut'&&!playlist.value.some(c=>c.origin===shotId))mode.value='main';
        selectShot(shotId,mode.value);return true
      }catch(e){tell(e);p.value={...p.value}}finally{saving.value=false}
    }
    function undo(){if(history.value.length)update(s=>Object.assign(s,history.value.at(-1)),true)}
    const flip=(a,id)=>a.includes(id)?a.filter(i=>i!==id):[...a,id];
    function togglePerson(id){
      update(s=>{
        s.blocked=flip(s.blocked,id);
        s.mosaic=s.mosaic.filter(i=>i!==id);
        delete s.mosaic_styles[id];
      })
    }
    function firstMask(rows){
      return rows.find(c=>!c.mosaic_full&&!c.mosaic_review)||rows.find(c=>!c.mosaic_full)||rows[0]
    }
    async function setMask(id,enable,spec,shotId,offset){
      const wasMasked=masked(id);
      if(enable===wasMasked&&!spec)return;
      const previous=shotId||inspect.value.id,at=offset??(current.value?.id===previous?pos.value:0);
      const changed=await update(s=>{
        if(!s.blocked.includes(id))s.blocked.push(id);
        if(enable!==wasMasked)s.mosaic=flip(s.mosaic,id);
        if(!enable){delete s.mosaic_styles[id];return}
        if(spec)s.mosaic_styles[id]=spec;
        if(wasMasked)return;
        // A user switching to mosaic expects to see the original shot again.
        // Keep unrelated pins and explicit exclusions, and let Undo restore all pins.
        const future=futurePeople(s);
        for(const key of Object.keys(s.overrides)){
          const shot=future(key);
          if(!shot.exclude&&shot.targets.includes(id)&&shot.targets.every(i=>s.mosaic.includes(i)))delete s.overrides[key];
        }
      });
      if(!changed||!enable)return changed;
      const affected=p.value.plan.filter(c=>c.action==='mosaic'&&c.mosaic_people.includes(id));
      const target=affected.find(c=>c.id===previous)||firstMask(affected);
      if(target)selectShot(target.id,'cut',target.id===previous?at:0);
      else tell('当前方案没有可打码的镜头，请核对人物标记、其他出镜限制和禁用设置。')
      return true
    }
    const mask=Vue.reactive(useMasks({p,modal,inspect,byId,camera,api,maskRect,personLabel,pause,setMask,saving,shotNo,pos}));
    function toggleForeground(){update(s=>s.disable_foreground=!s.disable_foreground)}
    function edit(key,value){const id=inspect.value.id;update(s=>{s.edits[id]={...s.edits[id],[key]:value}})}
    function mark(id){edit('people',flip(inspect.value.people,id))}
    async function override(id){
      const key=inspect.value.id;
      await update(s=>{if(id)s.overrides[key]=id;else delete s.overrides[key]});
      if((id==='crop'||byId.value[id]?.role==='alt')&&p.value.settings.overrides[key]===id)selectShot(key,'cut')
    }
    window.addEventListener('keydown',e=>{
      if(modal.value){if(e.key==='Escape')mask.selecting?mask.cancelSelection():close();return}
      if(!p.value||e.target.closest('input,textarea,select,button'))return;
      if(e.code==='Space'){e.preventDefault();play()}
      if(e.key==='ArrowLeft')prev();if(e.key==='ArrowRight')next();
    });
    (async()=>{
      try{
        list.value=await api('projects');
        const params=new URLSearchParams(window.location.search);
        const target=params.get('project');
        const selected=target===null?list.value[0]:list.value.find(item=>item.id===target);
        if(selected){
          await openProject(selected.id);
          const who=params.get('mask');
          if(who&&p.value?.people.some(person=>person.id===who))mask.open(who);
        }
        else if(target!==null){modal.value='projects';tell('找不到指定的本地工程，请重新选择')}
      }catch(e){tell(e)}finally{ready.value=true}
    })();
    return {p,ready,isDemo,modal,error,history,saving,mode,player,stage,scroller,playError,muted,job,files,newName,drag,newPerson,renameId,output,titles,status,list,
      preparing,usingReel,cast,distant,showOther,masked,setMask,nextMask,maskCanvas,protectedPreview,maskWarnings,autoMaskHere,demoUrl,mask,
      report,audioMode,align,lockedLength,speedRange,draft,exportTime,hasAudio,soundModes,shotNo,activeCrop,cropStyle,sourceRatio,analyzeCuts,watchCut,halfSeconds,pos,
      traces,showTracks,overlays,linkCount,pairs,linked,syncMethods,camera,lagText,pairId,pairPos,pairLength,leftCam,rightCam,comparing,pair,pairMain,scrubPair,startCompare,choosePair,showSync,togglePair,editPair,
      index,running,current,inspect,sequence,decision,total,elapsed,playlist,mainShots,alternates,events,byId,stats,mainStarts,modeLabel,runTime,pad,fmt,exact,dur,path,first,name,countPerson,
      tracks,reviewTracks,across,visibleBodies,held,body,assignTo,filterBody,reference,trackKind,chooseBody,showBodies,locate,bindBody,personLabel,selectFilter,
      bodyChoices,choice,choiceKey,rejectChoice,uniformTracks,trackMap,hitReviews,toggleForeground,
      lastCheck,auditPlayer,inspection,selectedRisk,statusNames,timelineRisks,checkedAlerts,ack,auditTime,evidenceStyle,
      ...useClues({p,modal,inspect,camera,pause,tell,update}),
      mayPublish,pickRisk,openCheck,reviewRisk,fixRisk,rescan,kindLabel,riskLabel,
      actionable,protectIds,selection,toggleProtect,selectActions,applyProtection,auditTick,listenRisk,revisit,
      voiceRange,resetRange,validRange,displayInterval,
      denied,restricted,openProject,library,close,begin,addFiles,importAll,askExport,render,rename,storePerson,undo,togglePerson,edit,mark,override,findPerson,
      reviewed,reviewKey,remaining,edited,cutDuration,reviewSource,replacements,openSource,markReview,pendingReview,play,pause,seek,advance,prev,next,selectShot,pickFile,changeMode,fullscreen,playbackError}
  }
});
app.component('i-c',IC);app.mount('#app');
