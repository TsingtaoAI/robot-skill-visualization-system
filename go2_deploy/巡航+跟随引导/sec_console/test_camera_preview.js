// Real preview script, deterministic transport failures; no robot or network.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
function fixture() {
  let now=100, next=0, painted=0, closed=0;
  const timers=new Map(), intervals=[], plans=[], calls=[], events={};
  const nodes=new Map();
  function node(id) {
    if(!nodes.has(id)) {
      const classes=new Set();
      nodes.set(id,{hidden:false,textContent:'',width:640,height:480,
        classList:{add:k=>classes.add(k),remove:k=>classes.delete(k),contains:k=>classes.has(k),
          toggle(k,on){if(on===undefined)on=!classes.has(k);on?classes.add(k):classes.delete(k);return on;}},
        setAttribute(){},getContext(){return {drawImage(){painted++;},clearRect(){}};}});
    }
    return nodes.get(id);
  }
  const document={hidden:false,getElementById:node,addEventListener:(k,v)=>events[k]=v};
  const context={document,window:{addEventListener:(k,v)=>events[k]=v},
    location:{href:'http://fixture:8902/'},token:'fixture',URL,AbortController,
    performance:{now:()=>now},localStorage:{getItem:()=>null,setItem(){}},
    setTimeout(fn,ms){const id=++next;timers.set(id,{fn,ms});return id;},clearTimeout:id=>timers.delete(id),
    setInterval:fn=>intervals.push(fn),
    async fetch(url,{signal}) {
      calls.push({url:new URL(url),signal});
      const p=plans.shift();assert(p,'unexpected request');now+=p.elapsed||0;
      if(p.error)throw Error(p.error);
      const headers=new Map(Object.entries({'X-SEC-Frame-Id':String(p.seq??1),'X-SEC-Frame-Age-Ms':String(p.age??100),...p.headers}));
      return {status:p.status??200,ok:!(p.status>=400),headers:{get:k=>headers.has(k)?headers.get(k):null},blob:async()=>p};
    },
    async createImageBitmap(p){if(p.decode)await p.decode;return {width:640,height:480,close(){closed++;}};}
  };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'web/camera-preview.js'),'utf8'),context);
  async function step(p) {
    plans.push(p);
    const entry=[...timers].find(([,t])=>t.ms!==2600);assert(entry,'missing retry');
    timers.delete(entry[0]);now+=entry[1].ms;await entry[1].fn();
  }
  return {node,document,events,calls,timers,step,intervals,advance:ms=>now+=ms,
    get painted(){return painted;},get closed(){return closed;}};
}
(async()=>{
  const f=fixture();
  await f.step({elapsed:1300,age:400,headers:{'X-SEC-Frame-Wait-Ms':'1200'}});
  assert.equal(f.painted,1,'a newly arrived frame survives a long poll');
  assert.equal(f.node('cameraPlaceholder').hidden,true);
  await f.step({status:204,elapsed:50});
  assert.equal(f.node('cameraPlaceholder').hidden,true,'no new frame is not a disconnect while displayed frame is fresh');
  f.advance(1100);f.intervals.forEach(fn=>fn());
  assert.equal(f.node('cameraPlaceholder').hidden,false,'old picture loses live status at its true age');
  await f.step({seq:2,elapsed:1700,age:100,headers:{'X-SEC-Frame-Wait-Ms':'0'}});
  assert.equal(f.painted,1,'genuinely delayed delivery is rejected');
  await f.step({error:'Failed to fetch'});
  assert.match(f.node('cameraStatus').textContent,/自动重连/);
  await f.step({seq:3,age:100});
  assert.equal(f.painted,2,'network recovery resumes automatically');
  await f.step({seq:1,age:100});
  assert.equal(f.painted,3,'service restart with reset sequence recovers');
  await f.step({seq:2,age:100,elapsed:100,headers:{'X-SEC-Frame-Wait-Ms':'10000'}});
  assert.equal(f.painted,3,'invalid timing cannot bypass age gate');
  let release;const decode=new Promise(resolve=>release=resolve);
  const pending=f.step({seq:4,decode});
  await new Promise(resolve=>setImmediate(resolve));
  f.document.hidden=true;f.events.visibilitychange();release();await pending;
  assert.equal(f.painted,3,'hidden page cannot paint an old in-flight frame');
  assert.equal(f.timers.size,0);
  f.document.hidden=false;f.events.visibilitychange();
  await f.step({seq:5});assert.equal(f.painted,4);
  f.node('cameraLiveToggle').onclick();
  assert.equal(f.timers.size,0,'manual off stays off');
  assert(f.calls.every(c=>c.url.port==='8903'&&c.url.pathname==='/frame'));
  assert.equal(f.closed,7,'decoded bitmaps are released including discarded frames');
  console.log('PASS camera timing, stale guard, retry, restart, visibility and manual-off scenarios');
})().catch(error=>{console.error(error);process.exitCode=1;});
