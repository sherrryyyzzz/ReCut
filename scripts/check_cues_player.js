const fs=require('fs'),vm=require('vm'),assert=require('assert');
const html=fs.readFileSync('data/output/cues-stress/index.html','utf8');
const js=fs.readFileSync('data/output/cues-stress/development/stats.js','utf8');
const ctx=vm.createContext({window:{}});
vm.runInContext(js,ctx);
let ok=0, clicks=0, timepoints=0;
for(const state of process.argv.includes('--dev')?['old']:['normal']){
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
     vm.runInContext(fs.readFileSync('data/output/cues-stress/'+m[1],'utf8'),player);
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
   assert.equal(byId.scores.children.length,16);
   assert.equal(byId.seats.children.length,4);
   assert.equal(byId.files.children.length,5);
   const metrics=folder==='blind'?player.window.DIALOGUE.after.scores:ctx.window.DIALOGUE.after.scores;
   assert.equal(byId.events.children.length,Math.max(1,metrics.reaction_total+metrics.brief_total));
   assert.equal(film.src,folder+'/comparison.mp4');
   if(state==='pending'){
     if(state!=='zero')click(byId.events.children[0]);
     click(buttons.find(b=>b.dataset.mode==='after'));ready();
     assert(Math.abs(film.currentTime-12.08)<.001)
   }
   ready();
   const timing=JSON.parse(fs.readFileSync('data/output/cues-stress/'+folder+'/timing.json','utf8'));
   for(const [i,phase] of ['before','after'].entries()){
     const row=timing[phase], vals=byId.scores.children;
     assert.equal(vals[1].children[i+1].textContent,row.rare_on_camera.pct==null?'—':row.rare_on_camera.pct.toFixed(2)+'%');
     assert.equal(vals[8].children[i+1].textContent,metrics.brief_total?row.brief.on_time+' / '+metrics.brief_total:'—');
     assert.equal(vals[10].children[i+1].textContent,String(row.reactions.late));
     assert.equal(vals[11].children[i+1].textContent,String(row.reactions.missed));
     for(const e of [...row.reaction_detail,...row.brief_detail]){
       const delay=vm.runInContext('arrival(data.'+phase+'.timeline,'+JSON.stringify(e)+')',player);
       assert.strictEqual(delay,e.delay_ms);
     }
   }
   const changes=JSON.parse(fs.readFileSync('data/output/cues-stress/'+folder+'/evaluation.json','utf8'));
   if(changes.differences_s>0){
     const jump=byId.changes.children[0];click(jump);
     assert(film.currentTime>=0&&film.currentTime<96);
   }else assert.equal(byId.changes.textContent,'两版全程选镜相同');
   if(metrics.reaction_total+metrics.brief_total>0)for(let node of byId.events.children){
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
console.log('published data',{ok,clicks,timepoints})
