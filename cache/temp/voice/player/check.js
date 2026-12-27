const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('data/output/voice-stress/index.html','utf8');
const js=fs.readFileSync('data/output/independent-stress/stats.js','utf8');
const ctx=vm.createContext({window:{}});
vm.runInContext(js,ctx);
let ok=0, clicks=0, timepoints=0;
for(const state of ['empty','old','normal','zero','pending']){
 const byId={};
 class Node{
   constructor(tag='div',id){
      this.id=id;this.tag=tag;this.attr={};this.dataset={};this.children=[];this.textContent='';
      this.classList={toggle:(k,v)=>this[k]=v};this.style={setProperty:(k,v)=>this[k]=v};
   }
   getBoundingClientRect(){return {left:0,width:1000}}
   append(e){this.children.push(e)}
   replaceChildren(){this.children=[]}
   setAttribute(k,v){this.attr[k]=v}
   removeAttribute(k){delete this[k]}
   pause(){this.paused=true}
   play(){this.paused=false;return Promise.resolve()}
   load(){this.readyState=state==='pending'?0:1;this.currentTime=0;this.ontimeupdate();if(this.readyState&&this.src)this.onloadedmetadata()}
 }
 for(const [_,id] of html.matchAll(/ id="(\w+)"/g))byId[id]=new Node('div',id);
 const buttons=[];
 for(const [_,k,v] of html.matchAll(/ data-(case|mode)="(\w+)"/g)){let node=new Node('button');node.dataset[k]=v;buttons.push(node)}
 const document={getElementById:k=>byId[k],createElement:t=>new Node(t),querySelectorAll:s=>buttons.filter(n=>n.dataset[s.includes('mode')?'mode':'case'])};
 const player=vm.createContext({window:{},document,location:{hash:''}});
 for(const m of html.matchAll(/<script(?: src="(.*?)")?>([\s\S]*?)<\/script>/g)){
   if(m[1]){
     if(state==='empty'||(m[1].startsWith('blind')&&state==='old'))continue;
     vm.runInContext(js,player);
     if(m[1].startsWith('blind')){
       player.window.DIALOGUE.labels.meeting='synthetic';
       player.window.DIALOGUE.after.timeline[2].agent='C';
     }
     if(state==='zero'){
       for(const k of ['before','after']){
         let s=player.window.DIALOGUE[k].scores;
         s.reaction_events=[];s.brief=[];s.brief_total=s.reaction_total=0;
       }
     }
   }else vm.runInContext(m[2],player);
 }
 const film=byId.film;
 const ready=()=>{if(!film.readyState){film.readyState=1;film.onloadedmetadata()}};
 function click(node,e={}){
   assert(node?.onclick);node.onclick(e);clicks++;
 }
 for(let folder of ['development','blind','development']){
   click(buttons.find(b=>b.dataset.case===folder));
   const present=state!=='empty'&&!(folder==='blind'&&state==='old');
   assert.strictEqual(byId.content.hidden,!present);
   if(!present){assert(!film.src);continue}
   assert.equal(byId.scores.children.length,11);
   assert.equal(byId.seats.children.length,4);
   assert.equal(byId.files.children.length,4);
   assert.equal(byId.events.children.length,state==='zero'?1:6);
   assert.equal(film.src,folder+'/comparison.mp4');
   if(state==='pending'){
     if(state!=='zero')click(byId.events.children[0]);
     click(buttons.find(b=>b.dataset.mode==='after'));ready();
     assert(Math.abs(film.currentTime-12.08)<.001)
   }
   ready();
   if(folder==='blind'){
     const jump=byId.changes.children[0];click(jump);
     const r=player.window.DIALOGUE.after.timeline[2];
     assert.equal(film.currentTime,r.start-1);
   }else assert.equal(byId.changes.textContent,'两版全程选镜相同');
   if(state!=='zero')for(let node of byId.events.children){
     click(node);assert(!film.paused);assert(film.currentTime>=0&&film.currentTime<96);
   }
   for(const row of byId.seats.children)click(row.children[0].children[0]);
   for(const line of byId.tracks.children.slice(1)){
      const lane=line.children[1];
      for(const t of [0,.2,.6,1]){click(lane,{detail:1,clientX:1000*t});assert(Math.abs(film.currentTime-96*t)<.05)}
      lane.onkeydown({key:'ArrowLeft',preventDefault(){}});assert(Math.abs(film.currentTime-94.96)<.01);
   }
   for(let m of ['before','after','comparison']){
     const t=film.currentTime;
     click(buttons.find(b=>b.dataset.mode===m));ready();
     assert.equal(film.currentTime,t);
     assert.equal(film.src,folder+'/'+m+'.mp4');
   }
   for(let j=0;j<2880;j++){
     let t=film.currentTime=j/30;film.ontimeupdate();timepoints++;
     const d=folder==='blind'?player.window.DIALOGUE:ctx.window.DIALOGUE;
     const find=(v,key)=>d[v][key].find(r=>r.start<=t&&r.end>t)?.agent||'—';
     for(const [k,key] of [['shown','timeline'],['voices','speakers']]){
       assert.equal(byId[k].textContent,find('before',key)+' → '+find('after',key));
     }
   }
   ok++;
 }
}
console.log('old and simulated data only',{ok,clicks,timepoints})
