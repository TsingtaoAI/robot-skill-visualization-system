// Offline UI scheduling checks; never connects to a browser or robot.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname,'web/telemetry.js'),'utf8');
function fixture() {
  let clock = 1000, mode = 'success', release, count = {nav:0,studio:0,draw:0,api:0};
  const widgets = new Map();
  const widget = selector => {
    if (!widgets.has(selector)) widgets.set(selector,{classList:{toggle(){}},replaceChildren(){},append(){}});
    return widgets.get(selector);
  };
  const state={robot:null,live:false};
  const response={connected:true,navigation:{wall_time:100,telemetry_age_s:.1},snapshot:{}};
  const ctx=vm.createContext({
    performance:{now:()=>clock},state,$:widget,
    api:async()=>{count.api++;if(mode==='failure')throw Error('offline');
      if(mode==='pending')await new Promise(resolve=>{release=resolve;});return response;},
    document:{createTextNode:text=>text},el:()=>({}),
    navUpdate:()=>{count.nav++;count.studio++;widget('#navStart').disabled=vm.runInContext('navigationDataAge(state.robot?.navigation)>3',ctx);},
    studioRefresh:()=>count.studio++,draw:()=>count.draw++,lastMapUpdate:0
  });
  vm.runInContext(source,ctx);
  return {ctx, count, widgets, state, widget, setMode:v=>mode=v, setClock:v=>clock=v, release:()=>release(), poll:()=>vm.runInContext('poll()',ctx)};
}
(async()=>{
  const f=fixture();await f.poll();
  assert.deepEqual(f.count,{nav:1,studio:1,draw:1,api:1});
  assert.equal(f.widget('#navStart').disabled,false);
  f.setMode('pending');const pending=f.poll();
  f.setClock(5000);await f.poll();
  assert.equal(f.count.api,2,'do not overlap state requests');
  assert.equal(f.widget('#navStart').disabled,true,'age must advance while HTTP is stuck');
  f.release();await pending;
  assert.equal(f.widget('#navStart').disabled,true,'request time is part of evidence age');
  f.setMode('success');await f.poll();assert.equal(f.widget('#navStart').disabled,false);
  f.setClock(9000);f.setMode('failure');await f.poll();
  assert.equal(f.widget('#navStart').disabled,true,'fast HTTP failures must also age old data');
  assert.equal(f.widget('#newScan').disabled,true);
  assert.equal(f.widget('#sessionState').textContent,'控制台连接中断');
  f.setMode('success');await f.poll();assert.equal(f.widget('#newScan').disabled,false);
  console.log('PASS: one render per response, stalled-request aging, no overlap, error and recovery');
})().catch(error=>{console.error(error);process.exitCode=1;});
