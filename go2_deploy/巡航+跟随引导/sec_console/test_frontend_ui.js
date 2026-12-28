// Actual page DOM and scripts with disposable map/API fixtures. No robot access.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const { JSDOM, VirtualConsole } = require('jsdom');
const web = path.join(__dirname, 'web');
const errors = [];
const output = new VirtualConsole();
output.on('jsdomError', error => errors.push(error));
const dom = new JSDOM(fs.readFileSync(path.join(web, 'index.html'), 'utf8').replaceAll('__TOKEN__', 'fixture-token'), {
  url: 'http://sec-test.invalid:8902/?token=fixture-token', runScripts: 'outside-only', pretendToBeVisual: true, virtualConsole: output
});
const w = dom.window;
const calls = [];
const map = { id: 'map_one', name: 'Fixture map', created_at: 1, waypoint_count: 2, grid_sha256: 'fixture-hash' };
const grid = { w: 4, h: 4, resolution: .5, origin: [0,0], data: Array(16).fill(0) };
grid.data[5] = -1; grid.data[15] = 100;
let points = { revision: 0, waypoints: [{id:'p1',name:'Point 1',x:.25,y:.25,yaw:0},{id:'p2',name:'Point 2',x:1.25,y:.25,yaw:0}], route:{waypoint_ids:['p1','p2'],loop:false} };
w.fetch = async (input, options={}) => {
  const url = new URL(input, w.location.href), method = options.method || 'GET';
  calls.push({path:url.pathname,method,body:options.body});
  let value;
  if (url.port === '8905') value = {settings:{enabled:false,shots:3},health:{ready:false}};
  else if (url.pathname === '/api/maps') value = {maps:[map]};
  else if (url.pathname === '/api/maps/map_one/grid') value = grid;
  else if (url.pathname === '/api/maps/map_one/waypoints') {
    if (method === 'PUT') points = {...JSON.parse(options.body),revision:points.revision+1};
    value = points;
  } else if (url.pathname === '/api/maps/map_one') {
    if (method === 'PATCH') map.name = JSON.parse(options.body).name;
    value = map;
  } else if (url.pathname === '/api/status') value = {connected:true,current:null,operation:null,snapshot:{},navigation:{available:true,state:'idle',motion_enabled:false,current:null}};
  else if (url.pathname === '/api/capabilities') value = {mapping:'available',navigation:'available'};
  else throw Error('Unexpected fixture request '+method+' '+url.href);
  return {ok:true,status:200,json:async()=>JSON.parse(JSON.stringify(value))};
};
w.confirm = () => true;
w.ResizeObserver = class { observe(){} disconnect(){} };
w.setInterval = () => 1;
// Do not activate camera fetch timers; camera buttons and cancellation still run.
w.setTimeout = () => 1;
w.clearTimeout = () => {};
w.HTMLCanvasElement.prototype.getBoundingClientRect = () => ({left:0,top:0,width:800,height:600});
w.HTMLCanvasElement.prototype.getContext = function(){
  return new Proxy({canvas:this,createImageData:(a,b)=>({data:new Uint8ClampedArray(a*b*4)}),measureText:()=>({width:40})}, {get:(o,k)=>k in o?o[k]:(()=>{})});
};
w.HTMLElement.prototype.setPointerCapture = function(){};
w.HTMLElement.prototype.releasePointerCapture = function(){};
w.HTMLElement.prototype.hasPointerCapture = () => false;
w.HTMLDialogElement.prototype.showModal = function(){this.open=true;};
w.HTMLDialogElement.prototype.close = function(){this.open=false;};
for (const element of w.document.querySelectorAll('script')) {
  if (element.src) vm.runInContext(fs.readFileSync(path.join(web,new URL(element.src).pathname), 'utf8'),dom.getInternalVMContext(),{filename:element.src});
  else vm.runInContext(element.textContent,dom.getInternalVMContext());
}
const flush = () => new Promise(resolve => setImmediate(resolve));
(async()=>{
  try {
    await flush(); await flush();
    assert.equal(w.eval('state.id'), 'map_one');
    assert.equal(w.document.querySelectorAll('#waypointList .wp-row').length,2);
    assert.equal(w.eval('typeof waypointHeading.render'),'function');
    assert.equal(calls.some(c=>c.method!=='GET'),false,'page startup cannot submit motion');
    w.eval("selectPoint('p1')");
    const toggle=w.document.getElementById('headingEditToggle');
    toggle.checked=true;toggle.dispatchEvent(new w.Event('change'));
    w.document.getElementById('headingHandle').dispatchEvent(new w.KeyboardEvent('keydown',{key:'ArrowLeft',bubbles:true}));
    assert(Math.abs(w.eval('state.doc.waypoints[0].yaw')-Math.PI/180)<1e-8);
    assert.equal(w.eval('state.dirty'),true);
    await w.eval('savePoints()');
    assert.equal(points.revision,1);
    assert.equal(w.eval('state.dirty'),false);
    // Native drag events exercise the real route DOM and the existing save API.
    w.eval("state.doc.waypoints.push({id:'p3',name:'Point 3',x:.25,y:1.25,yaw:0});state.doc.route.waypoint_ids.push('p3');renderRoute()");
    const routeOrder=()=>JSON.parse(w.eval('JSON.stringify(state.doc.route.waypoint_ids)'));
    const handle=id=>[...w.document.querySelectorAll('.route-handle')].find(b=>b.dataset.id===id);
    const drag=(id,target,after=false)=>{
      const data={setData(){},effectAllowed:'',dropEffect:''};
      const send=(node,type,y=0)=>{
        const event=new w.Event(type,{bubbles:true,cancelable:true});
        Object.defineProperties(event,{dataTransfer:{value:data},clientY:{value:y}});
        node.dispatchEvent(event);return event;
      };
      send(handle(id),'dragstart');
      const row=handle(target).parentElement;
      row.getBoundingClientRect=()=>({top:0,height:40});
      send(row,'dragover',after?35:5);send(row,'drop',after?35:5);
    };
    const beforeDragCalls=calls.length;
    drag('p1','p3',true);
    assert.deepEqual(routeOrder(),['p2','p3','p1']);
    assert.equal(w.eval('state.dirty'),true);
    assert.equal(calls.length,beforeDragCalls,'drag only edits the local route until save');
    assert.deepEqual([...w.document.querySelectorAll('.route-position')].map(n=>n.textContent),['1','2','3']);
    await w.eval('savePoints()');
    assert.deepEqual(points.route.waypoint_ids,['p2','p3','p1']);
    assert.equal(points.revision,2);
    assert.equal(points.waypoints.find(p=>p.id==='p1').yaw,Math.PI/180,'reorder preserves waypoint coordinates and heading');
    drag('p1','p2');assert.deepEqual(routeOrder(),['p1','p2','p3']);
    handle('p1').dispatchEvent(new w.KeyboardEvent('keydown',{key:'ArrowDown',bubbles:true,cancelable:true}));
    assert.deepEqual(routeOrder(),['p2','p1','p3'],'keyboard and drag share ordering logic');
    const unchanged=routeOrder();
    w.eval('state.live=true');drag('p1','p3',true);
    assert.deepEqual(routeOrder(),unchanged,'live mapping cannot accept a drag');
    w.eval('state.live=false;clearRouteDrag()');
    w.eval("routeDrag={id:'p1',map:'another-map',doc:state.doc}");
    const foreign=new w.Event('drop',{bubbles:true,cancelable:true});
    handle('p3').parentElement.dispatchEvent(foreign);
    assert.deepEqual(routeOrder(),unchanged,'drag from another map is discarded');
    w.eval('clearRouteDrag()');
    await w.eval('savePoints()');
    w.document.getElementById('cameraToggle').click();
    assert.equal(w.localStorage.getItem('sec.camera.windowOpen'),'false');
    w.document.getElementById('cameraLiveToggle').click();
    assert.equal(w.localStorage.getItem('sec.camera.liveEnabled'),'false');
    w.eval('beginMapEdit()');
    await flush();
    w.document.getElementById('editedMapName').value='Renamed fixture';
    await w.eval('saveMapEdit()');
    assert.equal(map.name,'Renamed fixture');
    assert(calls.some(c=>c.method==='PATCH'&&c.path==='/api/maps/map_one'));
    assert(!calls.some(c=>c.method!=='GET'&&/navigation|localization|robot|scan/.test(c.path)));
    // Same rendered page: cache, clock skew, interruption, recovery and reboot.
    const liveNav = {
      current:{id:'nav_test',active:true,map_id:'map_one'}, session_id:'nav_test',
      map_id:'map_one',wall_time:100,telemetry_age_s:.1,state:'moving',motion_enabled:true,
      message:'正在前往测试点',pose:[0,0,0],body:{soc:80},
      localization:{ready:true,std_xy_m:.02,std_yaw_deg:2},alignment:{ready:true,ratio:.9},
      status_evidence:{freshness:'fresh',source:'robot',reason:'已核实'},
    };
    w.testNav=liveNav;
    w.eval("state.live=false;state.id='map_one';state.robot={connected:true,connection_age_s:0,navigation:testNav};recordNavigationReceipt(testNav,performance.now());navUpdate();refreshConnectionDisplay()");
    assert.strictEqual(w.document.getElementById('stopPatrol').onclick,w.document.getElementById('stopNav').onclick,'one shared stop handler');
    const text = id => w.document.getElementById(id).textContent;
    assert.equal(text('navBadge'),'导航中');
    assert.equal(text('quickBattery'),'80%','host wall-clock skew must not hide fresh telemetry');
    assert.equal(text('quickLocation'),'2cm');
    assert(text('sshState').includes('SSH 可达'));
    w.eval("testNav.telemetry_age_s=10;recordNavigationReceipt(testNav,performance.now());navUpdate()");
    assert.equal(text('navBadge'),'当前状态未知');
    assert(text('navMessage').includes('历史记录：正在前往测试点'));
    assert.equal(text('quickBattery'),'—');
    assert(w.document.getElementById('startNav').disabled);
    assert(!w.document.getElementById('stopNav').disabled,'stop remains available for unresolved active session');
    assert(!w.document.getElementById('stopPatrol').disabled,'patrol stop also remains available with stale data');
    w.eval("drawNavigation({save(){},restore(){},translate(){},rotate(){},beginPath(){},moveTo(){},lineTo(){},closePath(){},fill(){},stroke(){},fillText(t){if(!t.includes('最后位置'))throw Error('unlabelled stale pose')}})");
    w.eval("testNav.telemetry_age_s=.1;testNav.status_evidence={freshness:'unverified',reason:'仅有缓存'};recordNavigationReceipt(testNav,performance.now());navUpdate()");
    assert.equal(text('navBadge'),'当前状态未知');
    w.eval("testNav.status_evidence={freshness:'fresh'};recordNavigationReceipt(testNav,performance.now());consoleReachable=false;navUpdate();refreshConnectionDisplay()");
    assert.equal(text('navBadge'),'当前状态未知','HTTP outage must immediately invalidate the display');
    assert(!w.document.getElementById('sshDot').classList.contains('online'));
    assert(text('sshState').includes('工作台连接中断'));
    w.eval("recordNavigationReceipt(testNav,performance.now());navUpdate()");
    assert.equal(text('navBadge'),'导航中');
    w.eval("testNav.current.active=false;testNav.status_evidence={freshness:'invalidated',reason:'机器狗已重启，旧任务已失效'};recordNavigationReceipt(testNav,performance.now());navUpdate()");
    assert.equal(text('navBadge'),'当前状态未知','shell must not overwrite reboot evidence with idle');
    assert(text('navMessage').includes('机器狗已重启'));
    assert(!w.document.querySelector('.task-feedback').hidden);
    assert(!calls.some(c=>c.method!=='GET'&&/navigation|localization|robot|scan/.test(c.path)),'status recovery cannot start or renew a task');
    w.eval("testNav.current.active=true;testNav.run_id='run';testNav.state='network_hold';testNav.status_evidence={freshness:'fresh'};testNav.plan={id:'plan',revision:state.doc.revision,length_m:2,goal:{id:'p1',name:'Point 1'}};testNav.network_recovery={active:true,kind:'path',manual_required:true,pause_id:'pause'};recordNavigationReceipt(testNav,performance.now());navUpdate()");
    const resume = w.document.getElementById('resumeNav');
    assert.equal(text('navBadge'),'任务已保留 · 等待确认');
    assert(!resume.hidden && !resume.disabled);
    w.eval("testNav.telemetry_age_s=4;recordNavigationReceipt(testNav,performance.now());navUpdate()");
    assert(resume.hidden && resume.disabled,'stale task cannot be manually resumed');
    w.eval("testNav.telemetry_age_s=.1;testNav.plan.revision++;recordNavigationReceipt(testNav,performance.now());navUpdate()");
    assert(resume.disabled,'edited route cannot resume old task');
    w.eval("testNav.plan.revision--;recordNavigationReceipt(testNav,performance.now());navUpdate()");
    const originalFetch=w.fetch;
    let deferredResume=null;
    w.fetch=async(input,options={})=>{
      const pathname=new URL(input,w.location.href).pathname;
      if(['/api/navigation/resume','/api/navigation/heartbeat','/api/navigation/stop'].includes(pathname)){
        calls.push({path:pathname,method:options.method,body:options.body});
        if(pathname==='/api/navigation/resume'&&deferredResume)return deferredResume();
        return {ok:true,json:async()=>({session_id:'nav_test',run_id:'run',reviewing:true})};
      }
      return originalFetch(input,options);
    };
    await resume.onclick();
    const request=JSON.parse(calls.find(c=>c.path==='/api/navigation/resume').body);
    assert.deepEqual(request,{session_id:'nav_test',map_id:'map_one',run_id:'run',pause_id:'pause',plan_id:'plan',revision:points.revision});
    assert(calls.some(c=>c.path==='/api/navigation/heartbeat'),'explicit accepted review can renew same task heartbeat');
    let resolveResume;
    deferredResume=()=>new Promise(resolve=>{resolveResume=resolve});
    w.eval("state.robot.navigation=testNav;recordNavigationReceipt(testNav,performance.now());navUpdate()");
    const pending=w.eval("navCall('/api/navigation/resume',{})").then(()=>null,error=>error);
    w.eval('state.doc.route.loop=true;navBusy=true;navUpdate()');
    assert.equal(text('stopPatrol'),'终止循环巡航');
    assert(!w.document.getElementById('stopPatrol').disabled,'pending action must not disable termination');
    await w.document.getElementById('stopPatrol').onclick();
    assert.equal(calls.filter(c=>c.path==='/api/navigation/stop').length,1,'explicit patrol termination uses the existing stop API once');
    const heartbeatsAtStop=calls.filter(c=>c.path==='/api/navigation/heartbeat').length;
    resolveResume({ok:true,json:async()=>({session_id:'nav_test',run_id:'run',reviewing:true})});
    assert((await pending).message.includes('已请求停止'));
    assert.equal(w.eval('heartbeatSuppressed'),true);
    assert.equal(w.eval('heartbeatTarget'),null);
    assert.equal(calls.filter(c=>c.path==='/api/navigation/heartbeat').length,heartbeatsAtStop);
    assert.deepEqual(errors,[]);
    console.log('PASS: route drag/save/keyboard guards, explicit patrol termination; page, map, camera, state evidence; explicit continuation identity, stale guards and stop/late-response race (mock APIs only)');
  } finally { w.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
