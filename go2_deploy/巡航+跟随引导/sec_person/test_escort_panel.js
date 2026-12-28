// Offline UI contract tests; no camera, navigation, or robot access.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {JSDOM, VirtualConsole} = require('jsdom');

async function fixture() {
  const errors=[], vc=new VirtualConsole();vc.on('jsdomError', e=>errors.push(e));
  const dom=new JSDOM(fs.readFileSync(path.join(__dirname,'web/panel.html'),'utf8'), {
    url:'http://localhost:8910/?token=fixture',runScripts:'outside-only',pretendToBeVisual:true,virtualConsole:vc
  });
  const w=dom.window, calls=[], timers=[], intervals=[], painted=[];
  let now=0, hidden=false, holdStatus=null, failStatus=false, failEscort=false, failDestinations=false, frameId=0;
  const target={id:'target-1',label:'登记目标',updated_at:1,views:{front:{},back:{}}};
  const destination={map_id:'map-1',revision:3,waypoint_id:'point-1',map_name:'演示地图',name:'入口',x:1,y:2,yaw:0};
  const emptyEscort=()=>({enabled:false,phase:'cancelled',reason:'预演未开启',valid_for_ms:0,motion_enabled:false,executable:false});
  let state={phase:'stopped',source:'depth',fresh:false,frame:null,fps:10,target,
    identity_available:true,identity_matching:false,follow_preview:{enabled:false},escort_preview:emptyEscort()};
  function newFrame(distance=2) {
    return {frame_id:'frame-'+(++frameId),inference_ms:20,
      identity:{state:'matched',target_detection_id:7,similarity:.93},
      detections:[{id:7,box:[20,30,180,400],confidence:.9,distance_m:distance}]};
  }
  Object.defineProperty(w.performance,'now',{value:()=>now});
  Object.defineProperty(w.document,'hidden',{get:()=>hidden});
  w.setTimeout=fn=>{timers.push(fn);return timers.length;};w.clearTimeout=()=>{};
  w.setInterval=fn=>{intervals.push(fn);return intervals.length;};
  w.HTMLCanvasElement.prototype.getContext=()=>({drawImage(){},strokeRect(){},fillRect(){},
    fillText(text){painted.push(text);},measureText(){return {width:120};}});
  w.createImageBitmap=async()=>({close(){}});w.AbortController=AbortController;
  const response=data=>({ok:true,json:async()=>structuredClone(data)});
  w.fetch=async(url, options={})=>{
    calls.push({url,options});
    const body=options.body ? JSON.parse(options.body) : {};
    if(url==='/api/status'){
      if(failStatus)throw Error('status offline');
      if(holdStatus)return await holdStatus();
      return response(state);
    }
    if(url.startsWith('/api/frame?'))return {ok:true,blob:async()=>new Blob(['fixture'])};
    if(url==='/api/source'){
      assert.equal(state.phase,'stopped');state.source=body.source;return response(state);
    }
    if(url==='/api/start'){state.phase='running';state.fresh=true;state.frame=newFrame(9.9);return response(state);}
    if(url==='/api/stop'){state.phase='stopped';state.fresh=false;state.frame=null;state.escort_preview=emptyEscort();return response(state);}
    if(url==='/api/identity'){state.identity_matching=body.enabled;state.frame=newFrame(9.9);return response(state);}
    if(url==='/api/escort/destinations'){
      if(failDestinations)throw Error('destination offline');
      return response({destinations:[destination]});
    }
    if(url.startsWith('/api/escort/')){
      if(failEscort)throw Error('escort offline');
      if(url.endsWith('/start'))state.escort_preview={enabled:true,phase:'awaiting_rear',reason:'请换到深度相机前',
        destination:body.destination,front_confirmed:true,target_id:target.id,handed_off:false,valid_for_ms:0,
        distance_m:null,motion_enabled:false,executable:false,wait_distance_m:3,resume_distance_m:2.5};
      if(url.endsWith('/handoff')){
        state.source='depth';state.fresh=false;state.frame=null;state.escort_preview.handed_off=true;
      }
      if(url.endsWith('/stop'))state.escort_preview=emptyEscort();
      return response(state);
    }
    if(url==='/api/follow-preview'){
      state.follow_preview={enabled:body.enabled,valid_for_ms:300,reason:'建议停车',distance_m:2,bearing_deg:0,
        proposed_forward_mps:0,proposed_yaw_rps:0};return response(state);
    }
    throw Error('Unexpected API '+url);
  };
  w.eval(fs.readFileSync(path.join(__dirname,'web/panel.js'),'utf8'));
  const $=id=>w.document.getElementById(id);
  async function flush(){for(let i=0;i<5;i++)await new Promise(r=>setImmediate(r));}
  async function refresh(){await timers.findLast(fn=>fn.name==='loop')();await flush();}
  await flush();
  return {w,$,calls,painted,errors,target,destination,newFrame,flush,refresh,
    get state(){return state;},
    set state(value){state=value;},
    tick(ms){now+=ms;intervals.forEach(fn=>fn());},
    hidden(value){hidden=value;w.document.dispatchEvent(new w.Event('visibilitychange'));},
    failStatus(value){failStatus=value;},failEscort(value){failEscort=value;},failDestinations(value){failDestinations=value;},
    hold(fn){holdStatus=fn;},response,close(){dom.window.close();}
  };
}

async function prepareFront(f) {
  f.$('source').value='front_native';f.$('source').dispatchEvent(new f.w.Event('change'));await f.flush();
  f.$('start').click();await f.flush();await f.refresh();
  f.$('identity-start').click();await f.flush();await f.refresh();
  f.w.dispatchEvent(new f.w.CustomEvent('sec:destinations',{detail:[f.destination]}));
  f.$('escort-destination').value='0';f.$('escort-destination').dispatchEvent(new f.w.Event('change'));
}
async function main() {
  const f=await fixture();
  try {
    assert(f.calls.every(c=>c.url==='/api/status'),'opening only observes status; no automatic capture, source, identity, preview, or destination actions');
    assert.equal(f.$('source').value,'depth');
    assert.match(f.$('source-hint').textContent,/确认安装朝后/);
    await prepareFront(f);
    assert(f.$('follow-preview-panel').hidden,'front camera must hide depth-based follow preview');
    assert(f.painted.every(text=>!text.includes('9.90m')),'front bounding boxes never claim depth even if stale metadata includes it');
    assert(f.$('source').disabled,'source selector locks during capture');
    const sourceWrites=f.calls.filter(c=>c.url==='/api/source').length;
    f.$('source').value='depth';f.$('source').dispatchEvent(new f.w.Event('change'));await f.flush();
    assert.equal(f.calls.filter(c=>c.url==='/api/source').length,sourceWrites,'programmatic change cannot bypass running guard');
    assert.equal(f.$('source').value,'front_native');
    f.state.frame.identity.state='searching';await f.refresh();
    assert.equal(f.$('escort-start'),null,'only full-task deployment owns motion');
    f.state.escort_preview={enabled:true,phase:'awaiting_rear',destination:f.destination,
      handed_off:false,valid_for_ms:0,motion_enabled:false,executable:false};await f.refresh();
    assert(f.$('preview-start').disabled,'escort and follow previews are mutually exclusive');
    assert.equal(f.$('escort-handoff'),null,'manual switch button removed');
    assert(!f.$('escort-status').classList.contains('eligible'),'front-only confirmation is never green');
    assert.match(f.$('escort-status').textContent,/交接后相机/);
    f.state.source='depth';f.state.fresh=false;f.state.frame=null;
    f.state.escort_preview.handed_off=true;await f.refresh();
    assert.equal(f.$('source').value,'depth');
    assert(!f.$('follow-preview-panel').hidden);
    assert(f.$('preview-start').disabled,'automatic handoff keeps follow preview disabled');
    assert.match(f.$('escort-status').textContent,/等待后相机画面/);
    assert(!f.calls.some(c=>c.url==='/api/escort/handoff'),'browser never drives handoff');
    f.state.fresh=true;f.state.frame=f.newFrame(2);
    await f.refresh();
    assert.match(f.$('escort-status').textContent,/确认同一客人/);
    Object.assign(f.state.escort_preview,{phase:'eligible',distance_m:2,valid_for_ms:300,reason:'同一目标和距离已核验'});
    await f.refresh();
    assert.equal(f.$('escort-status').textContent,'后视核验通过 · 等待后续引导');
    assert(f.$('escort-status').classList.contains('eligible'));
    f.tick(301);
    assert(!f.$('escort-status').classList.contains('eligible'),'local TTL clears green without waiting for HTTP');
    assert(!f.$('escort-detail').textContent.includes('2.00'),'expired distance removed');
    await f.refresh();
    let release;
    const staleResponse=structuredClone(f.state);
    f.hold(()=>new Promise(resolve=>{release=()=>resolve(f.response(staleResponse));}));
    const pending=f.refresh();await f.flush();f.hidden(true);release();await pending;
    assert(!f.$('escort-status').classList.contains('eligible'),'late status cannot restore green after hide');
    f.hold(null);f.hidden(false);await f.refresh();
    assert(f.$('escort-status').classList.contains('eligible'),'new visible status may re-evaluate fresh conditions');
    f.failStatus(true);await f.refresh();
    assert(!f.$('escort-status').classList.contains('eligible'),'network failure clears green immediately');
    f.failStatus(false);
    Object.assign(f.state.escort_preview,{phase:'waiting',distance_m:3.5,valid_for_ms:0,reason:'目标距离过远'});
    await f.refresh();assert.match(f.$('escort-status').textContent,/等待后方客人/);
    assert(!f.$('escort-status').classList.contains('eligible'));
    f.state.escort_preview={enabled:false,phase:'cancelled'};await f.refresh();
    assert.match(f.$('escort-status').textContent,/已结束/);
    assert(!f.calls.some(c=>/navigation|patrol|cmd_vel|robot\/stand|\/move/.test(c.url)),'no navigation or movement endpoint is called');
    for(const c of f.calls.filter(c=>c.options.method==='POST'))assert.equal(c.options.headers['X-SEC-Token'],'fixture');
    assert.deepEqual(f.errors,[]);
  } finally {f.close();}
  const failed=await fixture();
  try {
    failed.state.phase='error';await failed.refresh();
    assert(failed.$('source').disabled,'an errored source must still be explicitly stopped before switching');
    assert(!failed.$('stop').disabled,'error recovery retains the stop button');
    failed.$('stop').click();await failed.flush();await failed.refresh();
    assert(!failed.$('source').disabled,'successful stop makes source selection available again');
  } finally {failed.close();}
  const turning=await fixture();
  try {
    await prepareFront(turning);
    turning.state.reception_task={active:true};turning.state.turn={state:'turning',degrees:90};
    await turning.refresh();assert.match(turning.$('escort-status').textContent,/90.*180/);
    assert(turning.$('source').disabled);assert(turning.$('identity-stop').disabled);

  } finally {turning.close();}
  console.log('PASS escort UI: explicit source/destination/actions, front no depth, handoff after front exit, mutual exclusion, TTL/hide/late/failure invalidation, no navigation or motion API');
}
main().catch(error=>{console.error(error);process.exitCode=1;});
