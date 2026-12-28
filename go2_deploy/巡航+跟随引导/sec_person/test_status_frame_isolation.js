// Status/control must progress while a camera response is blocked or fails.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {JSDOM}=require('jsdom');
(async()=>{
 const dom=new JSDOM(fs.readFileSync(path.join(__dirname,'web/panel.html'),'utf8'),{url:'http://localhost:8910/?token=test',runScripts:'outside-only',pretendToBeVisual:true});
 const w=dom.window, timers=[],intervals=[],calls=[],connections=[];let now=100,release,frames=0,painted=0,hidden=false,slowStatus=false;
 Object.defineProperty(w.performance,'now',{value:()=>now});Object.defineProperty(w.document,'hidden',{get:()=>hidden});
 w.setTimeout=(fn,ms)=>{timers.push(fn);return timers.length;};w.clearTimeout=()=>{};w.setInterval=fn=>{intervals.push(fn);return intervals.length;};w.AbortController=AbortController;
 w.HTMLCanvasElement.prototype.getContext=()=>({drawImage(){painted++;},strokeRect(){},fillRect(){},fillText(){},measureText(){return {width:20};}});
 w.createImageBitmap=async()=>({close(){}});
 const state={phase:'running',source:'front_native',fresh:true,identity_matching:true,target:{id:'g',views:{}},frame:{frame_id:'f',detections:[],inference_ms:10},escort_preview:{enabled:true,phase:'awaiting_front'},reception_task:{id:'task',active:true,phase:'front'}};
 w.fetch=async(url,opts)=>{
  calls.push(url);
  if(url==='/api/status'){if(slowStatus)now+=3100;return {ok:true,json:async()=>structuredClone(state)};}
  if(url.startsWith('/api/frame')){frames++;return new Promise(resolve=>{release=resolve;});}
  if(url==='/api/reception-task/heartbeat')return {ok:true,json:async()=>state.reception_task};
  throw Error('unexpected '+url);
 };
 w.addEventListener('sec:connection',e=>connections.push(e.detail));
 for(const file of ['reception-task','panel'])w.eval(fs.readFileSync(path.join(__dirname,'web/'+file+'.js'),'utf8'));
 const flush=async()=>{for(let i=0;i<8;i++)await new Promise(r=>setImmediate(r));};
 await flush();
 for(let i=0;i<7;i++){now+=250;await timers.findLast(fn=>fn.name==='loop')();for(const fn of intervals)await fn();await flush();}
 assert.equal(frames,1,'at most one image in flight');
 assert(calls.filter(u=>u==='/api/status').length>=8,'frame fetch never blocks status polling');
 assert.equal(calls.filter(u=>u.endsWith('/heartbeat')).length,0,'deployed task is owned by backend, independent of frame/status polling');
 release({ok:false});await flush();assert(!connections.includes(false),'image failure is not a service disconnect');
 await timers.findLast(fn=>fn.name==='loop')();await flush();
 // A late frame from the front must not be painted after automatic rear handoff.
 state.source='depth';state.frame.frame_id='rear';await timers.findLast(fn=>fn.name==='loop')();
 release({ok:true,blob:async()=>new Blob(['frame'])});await flush();assert.equal(painted,0);
 const before=calls.filter(u=>u.endsWith('/heartbeat')).length;
 state.phase='reconnecting';state.fresh=false;state.frame=null;
 await timers.findLast(fn=>fn.name==='loop')();await flush();
 assert(w.document.getElementById('placeholder').textContent.includes('正在自动重连'));
 assert(!calls.includes('/api/start'),'display reconnect must not restart camera or deploy a task');
 state.phase='running';state.fresh=true;state.frame={frame_id:'recovered',detections:[],inference_ms:10};
 const beforeRecovery=frames;
 await timers.findLast(fn=>fn.name==='loop')();await flush();
 assert(frames>beforeRecovery,'fresh recovered stream automatically requests its image');
 slowStatus=true;await timers.findLast(fn=>fn.name==='loop')();for(const fn of intervals)await fn();
 assert.equal(calls.filter(u=>u.endsWith('/heartbeat')).length,before,'slow status replies do not manufacture fresh supervision');
 hidden=true;w.document.dispatchEvent(new w.Event('visibilitychange'));for(const fn of intervals)await fn();
 assert.equal(calls.filter(u=>u.endsWith('/heartbeat')).length,before,'hidden page cannot renew');
 dom.window.close();console.log('PASS status/image isolation: blocked frame, failed frame, source handoff, stale status and hidden-page supervision');
})().catch(e=>{console.error(e);process.exitCode=1;});
