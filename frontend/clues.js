'use strict';
// Keep edits local to the dialog until the user saves this project revision.
function useClues({p,modal,inspect,camera,pause,tell,update}){
  const {ref,computed,nextTick}=Vue;
  const profiles=ref({}),globalWords=ref(''),cluePerson=ref(''),audioSource=ref('');
  const samplePlayer=ref(null),sampleIn=ref(0),sampleOut=ref(0),listenEnd=ref(null);
  const availableAudio=computed(()=>p.value.videos.filter(v=>v.audio&&v.duration>=2));
  const audioClip=computed(()=>camera(audioSource.value));
  const personClues=computed(()=>profiles.value[cluePerson.value]);
  const unavailable=computed(()=>p.value.settings.blocked.filter(id=>!p.value.settings.clues?.[id]?.samples?.length).length);
  const clueCount=computed(()=>p.value.settings.keywords.length+Object.values(p.value.settings.clues)
    .reduce((n,c)=>n+c.words.length+c.samples.length,0));
  const canAdd=computed(()=>{
    const a=sampleIn.value,b=sampleOut.value;
    return !!audioClip.value&&!!personClues.value&&Number.isFinite(a)&&Number.isFinite(b)
      &&a>=0&&b<=audioClip.value.duration+.001&&b-a>=1.999999&&b-a<=20.000001&&personClues.value.samples.length<5
  });
  const split=s=>[...new Set(s.split(/[,，、;；\n]/).map(v=>v.trim()).filter(Boolean))];
  let returnTo='';
  function setSegment(at=0){
    listenEnd.value=null;samplePlayer.value?.pause();
    const duration=audioClip.value?.duration||0;
    sampleIn.value=Math.floor(Math.min(Math.max(0,at),Math.max(0,duration-3))*100)/100;
    sampleOut.value=Math.floor(Math.min(duration,sampleIn.value+5)*100)/100
  }
  function showClues(){
    pause();returnTo=modal.value==='export'?'export':'';
    const settings=p.value.settings;
    profiles.value=Object.fromEntries(p.value.people.map(({id})=>{
      const entry=settings.clues?.[id];
      return [id,{words:(entry?.words||[]).join('，'),samples:(entry?.samples||[]).map(x=>({...x}))}]
    }));
    globalWords.value=(settings.keywords||[]).join('，');
    cluePerson.value=settings.blocked[0]||p.value.people[0]?.id||'';
    audioSource.value=availableAudio.value.find(v=>v.id===inspect.value?.video)?.id||availableAudio.value[0]?.id||'';
    setSegment(audioSource.value===inspect.value?.video?inspect.value.start:0);
    modal.value='clues'
  }
  function markPoint(isIn){
    const pos=Math.round(samplePlayer.value.currentTime*100)/100;
    if(isIn)sampleIn.value=pos;
    else sampleOut.value=Math.min(pos,audioClip.value.duration)
  }
  function addSample(){
    if(!canAdd.value)return;
    const samples=personClues.value.samples;
    const shot={video:audioSource.value,start:sampleIn.value,end:sampleOut.value};
    if(samples.some(x=>x.video===shot.video&&x.start===shot.start&&x.end===shot.end))return tell('这段声音已添加。');
    samples.push(shot)
  }
  async function listen(item){
    if(item){
      audioSource.value=item.video;sampleIn.value=item.start;sampleOut.value=item.end;
      await nextTick()
    }
    const v=samplePlayer.value;if(!v)return;
    try{
      v.currentTime=sampleIn.value;listenEnd.value=sampleOut.value;await v.play()
    }catch{tell('无法试听，请检查素材音轨。')}
  }
  function checkSampleTime(){
    const v=samplePlayer.value;
    if(v&&listenEnd.value!=null&&v.currentTime>=listenEnd.value){
      v.pause();listenEnd.value=null
    }
  }
  async function saveClues(){
    const clues={},keywords=split(globalWords.value);
    if(keywords.length>40)return tell('全片关键词最多 40 个。');
    for(const [id,row] of Object.entries(profiles.value)){
      const words=split(row.words);
      if(words.length>24)return tell('每人最多添加 24 个文字关键词。');
      if(row.samples.length||words.length)clues[id]={samples:row.samples,words}
    }
    if([...keywords,...Object.values(clues).flatMap(c=>c.words)].some(w=>w.normalize('NFKC').replace(/[^\p{L}\p{N}]/gu,'').length<2||w.length>64))
      return tell('每个关键词最多 64 个字符，至少含两个文字或数字。');
    samplePlayer.value?.pause();
    const current=p.value.settings;
    if(JSON.stringify([current.clues,current.keywords])===JSON.stringify([clues,keywords])){
      modal.value=returnTo;return
    }
    const ok=await update(state=>{state.clues=clues;state.keywords=keywords});
    if(ok)modal.value=returnTo
  }
  return {globalWords,cluePerson,personClues,audioSource,availableAudio,audioClip,samplePlayer,sampleIn,sampleOut,
    unavailable,clueCount,canAdd,setSegment,showClues,markPoint,addSample,listen,checkSampleTime,saveClues}
}
