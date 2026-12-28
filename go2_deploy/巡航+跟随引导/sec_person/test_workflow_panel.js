const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {JSDOM}=require('jsdom');
async function fixture(){
 const dom=new JSDOM(fs.readFileSync(path.join(__dirname,'web/panel.html'),'utf8'),{url:'http://localhost:8910/?token=fixture',runScripts:'outside-only'}),w=dom.window,$=id=>w.document.getElementById(id);
 const calls=[],timers=[];let fail=false,now=100,held=null;
 w.AbortController=AbortController;w.Blob=Blob;w.createImageBitmap=async()=>({close(){}});
 w.setTimeout=(fn,ms)=>{timers.push(fn);return timers.length;};w.clearTimeout=()=>{};w.setInterval=()=>1;
 Object.defineProperty(w.document,'hidden',{get:()=>false});Object.defineProperty(w.performance,'now',{value:()=>now});
 w.HTMLCanvasElement.prototype.getContext=()=>({clearRect(){},drawImage(){},putImageData(){},createImageData(a,b){return {data:new Uint8ClampedArray(a*b*4)};},beginPath(){},arc(){},fill(){},fillText(){},strokeRect(){},fillRect(){},measureText(){return {width:100};}});
 const point={map_id:'m',map_name:'大厅',revision:1,waypoint_id:'w',name:'展厅',x:0,y:0,yaw:0};
 let state={phase:'stopped',source:'depth',target:{id:'guest',label:'来访客人',updated_at:1,views:{front:{}}},fresh:false,identity_matching:false,identity_available:true,turn_available:true,turn:{state:'idle'},escort_preview:{enabled:false,phase:'disabled'},follow_preview:{enabled:false}};
 function fresh(){state.fresh=true;state.frame={frame_id:'f',inference_ms:10,request_ms:100,source:state.source,detections:[],identity:{state:'searching',scores:[]}};state.phase='running';}
 w.fetch=async(url,options={})=>{
  const b=options.body?JSON.parse(options.body):null;calls.push({url,b});let result=state;
  if(url==='/api/status'){if(fail)throw Error('offline');}
  else if(url==='/api/source'){state.source=b.source;}
  else if(url==='/api/start'){if(held)await held();fresh();}
  else if(url==='/api/stop'){state.phase='stopped';state.fresh=false;state.identity_matching=false;}
  else if(url==='/api/identity'){state.identity_matching=b.enabled;}
  else if(url==='/api/reception-task/start'){state.reception_task={id:'task',active:true,phase:'to_waiting',message:'前往等待点'};result=state.reception_task;}
  else if(url==='/api/reception-task/stop'){state.reception_task={active:false,phase:'stopped'};result=state.reception_task;}
  else if(url==='/api/escort/start'){state.escort_preview={enabled:true,phase:'awaiting_front',destination:point};}
  else if(url==='/api/escort/stop'){state.escort_preview={enabled:false,phase:'cancelled'};state.turn={state:'idle'};}
  else if(url==='/api/escort/destinations')result={destinations:[point]};
  else if(url==='/api/reception')result={version:3,plan:{map_id:'m',revision:1,waiting_id:'w',stops:[{waypoint_id:'w',introduction:''}]}};
  else if(url.startsWith('/api/reception/grid'))result={w:2,h:2,resolution:1,origin:[0,0],data:[0,0,0,0]};
  else if(url==='/api/qwen/status')result={enabled:true,automatic:true,has_key:true,busy:false,job:null};
  else if(url==='/api/reception/introductions')result={enabled:false};
  else if(url.startsWith('/api/frame?'))return {ok:true,blob:async()=>new Blob(['frame'])};
  else throw Error('unexpected '+url);
  return {ok:true,json:async()=>structuredClone(result)};
 };
 for(const name of ['reception-task','workflow','panel','reception'])w.eval(fs.readFileSync(path.join(__dirname,'web/'+name+'.js'),'utf8'));
 async function flush(){for(let i=0;i<20;i++)await new Promise(r=>setImmediate(r));}
 async function refresh(){await timers.findLast(fn=>fn.name==='loop')();await flush();}
 await flush();return {w,$,calls,state,flush,refresh,fail(v){fail=v;},hold(fn){held=fn;},close(){dom.window.close();}};
}
(async()=>{
 const f=await fixture();try{
  const {$,calls,state}=f;
  assert.equal(calls.filter(c=>c.b).length,0,'opening only reads status/configuration');
  assert.equal($('summary-map').textContent,'大厅');assert.equal($('summary-guest').textContent,'来访客人');
  assert.equal($('escort-destination').value,'0','single saved destination selected without movement');
  assert(!$('deploy-reception').disabled);$('deploy-reception').click();await f.flush();await f.refresh();
  assert.deepEqual(calls.filter(c=>c.b).map(c=>c.url),['/api/reception-task/start']);
  assert.equal(calls.find(c=>c.b).b.reception_version,3);
  assert($('configuration-editor').disabled);assert(!$('stop-reception-task').disabled);
  state.reception_task.phase='turning';await f.refresh();
  assert.equal(f.w.document.querySelectorAll('#task-progress .current').length,1);
  f.w.document.querySelector('.nav-item[data-view="settings"]').click();
  assert($('page-task').hidden);assert(!$('page-settings').hidden);
  assert(!$('stop-reception-task').closest('[hidden]'),'stop remains accessible in settings');
  f.fail(true);await f.refresh();assert.match($('connection-state').textContent,/未连接/);
  assert(!$('stop-reception-task').disabled);assert(!/已停止/.test($('escort-detail').textContent));
  f.fail(false);$('stop-reception-task').click();await f.flush();assert(calls.some(c=>c.url==='/api/reception-task/stop'));
  assert(calls.every(c=>!c.url.includes('/navigation/')&&!c.url.includes('cmd_vel')));
 }finally{f.close();}
 console.log('PASS workflow: read-only open, saved configuration, one-click deployment, bound configuration, one active stage and stop across tabs/disconnect');
})().catch(e=>{console.error(e);process.exitCode=1;});
