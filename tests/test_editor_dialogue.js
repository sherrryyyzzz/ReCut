// Run with node --test tests/test_editor_dialogue.js. No server or media decoder needed.
'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const read = file => fs.readFileSync(path.join(__dirname, '../frontend', file), 'utf8');
const near = (a,b) => assert.ok(Math.abs(a-b) < 1e-6, `${a} != ${b}`);
function editor() {
  // Keep Vue's reactive refs and computed properties. Disable I/O and DOM watchers.
  const sandbox = vm.createContext({
    window:{addEventListener(){}}, FormData:class {}, fetch:()=>new Promise(()=>{}),
    useMasks:()=>({}), useClues:()=>({}), clearInterval
  });
  vm.runInContext(read('vendor/vue.js'),sandbox);
  const vue = sandbox.Vue;
  vue.watch = ()=>{};
  vue.createApp = options=>({component(){},mount(){sandbox.app=options.setup()}});
  vm.runInContext(read('editor.js'),sandbox);
  const app = sandbox.app;
  const shot = (id,video,start)=>({id,video,role:video==='m'?'main':'alt',start,end:start+8});
  app.p.value = {
    id:'test', rev:1, settings:{overrides:{}},
    videos:['m','d','b','c'].map(id=>({id,proxy:id+'.mp4'})),
    shots:[shot('m1','m',0),shot('m2','m',8),shot('m3','m',16),
           shot('d1','d',2),shot('d2','d',10),shot('b3','b',17),shot('c3','c',18)],
    plan:[
      {id:'m1',use:'m1',action:'keep'},
      {id:'m2',use:'d2',action:'replace',lead_in:.8,lead_shot:'d1'},
      {id:'m3',use:'c3',action:'replace',angles:[
        {use:'c3',start:0,end:2.8},{use:'b3',start:2.8,end:5.2},{use:'c3',start:5.2,end:8}
      ]}
    ]
  };
  app.player.value = {pause(){}, getAttribute(k){return this[k]},setAttribute(k,v){this[k]=v}};
  return app;
}

test('early cut moves both edges, preserves duration and locates the real source shot',()=>{
  const app=editor();
  app.audioMode.value='main';
  near(app.cutDuration(0),7.2);
  near(app.cutDuration(1),8.8);
  near(app.exportTime.value,24);
  near(app.runTime.value,24);
  assert.equal(app.speedRange.value,'');
  app.selectShot('m1','cut');
  app.seek(7.2);
  assert.equal(app.inspect.value.id,'m2');
  near(app.player.value.currentTime,9.2);
  app.seek(7.4);
  assert.equal(app.reviewSource.value.source.id,'d1');
  app.openSource(app.reviewSource.value);
  assert.equal(app.inspect.value.id,'d1');
  near(app.pos.value,7.4);
  app.selectShot('m2','cut');
  app.seek(8.5);
  assert.equal(app.reviewSource.value.source.id,'d2');
  near(app.reviewSource.value.at,.5);
  near(app.byId.value.m1.end,8);
  near(app.byId.value.d2.start,10);
});

test('repeated angles have independent review keys and open at their actual source time',()=>{
  const app=editor();
  app.selectShot('m3','main');
  assert.equal(app.replacements.value.length,3);
  app.openSource(app.replacements.value[2]);
  assert.equal(app.inspect.value.id,'c3');
  near(app.player.value.currentTime,23.2);
  app.selectShot('m3','cut');
  app.markReview();
  app.seek(18.8);
  assert.equal(app.replacements.value.length,1);
  assert.equal(app.replacements.value[0].source.id,'b3');
  near(app.replacements.value[0].at,2.8);
  app.seek(19.1);
  app.openSource(app.reviewSource.value);
  assert.equal(app.mode.value,'alt');
  assert.equal(app.inspect.value.id,'b3');
  near(app.player.value.currentTime,20.1);
  app.selectShot('m3','cut');
  app.seek(21.2);
  assert.equal(app.current.value.id,'c3');
  assert.equal(app.reviewed.value.has(app.reviewKey(app.current.value)),false);
  near(app.elapsed.value,21.2);
});

test('a whole-shot pin replaces the automatic angles and skipped rows produce no clips',()=>{
  const app=editor();
  app.p.value.settings.overrides.m3='b3';
  app.p.value.plan[2]={id:'m3',use:'b3',action:'replace'};
  app.selectShot('m3','main');
  assert.equal(app.replacements.value.length,1);
  app.selectShot('m3','cut');
  assert.equal(app.reviewSource.value.source.id,'b3');
  near(app.dur(app.current.value),8);
  app.p.value.plan[2]={id:'m3',use:null,action:'skip'};
  near(app.cutDuration(2),0);
  near(app.runTime.value,16);
});
