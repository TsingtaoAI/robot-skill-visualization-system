// Real display polling/drawing selector with simulated source and HTTP faults.
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const code=fs.readFileSync(path.join(__dirname,'web/telemetry.js'),'utf8');
let clock=0, calls=0, frames=[], mode='ok', release, stamp=0;
const navigation={current:{active:true,id:'nav',robot_boot_id:'boot'},map_id:'map',
  wall_time:100,telemetry_age_s:.1,pose:[99,99,0],status_evidence:{freshness:'fresh'}};
const state={id:'map',live:false,robot:{navigation}};
const document={hidden:false};
const context=vm.createContext({state,document,performance:{now:()=>clock},
  AbortController,setTimeout,clearTimeout,token:'fixture',
  draw:()=>frames.push(vm.runInContext('navigationDisplay(state.robot.navigation)',context)),
  fetch:async(url,options)=>{
    calls++;assert.equal(url,'/api/navigation/display');
    assert.equal(options.method,undefined,'display polling is GET only');
    if(mode==='pending')await new Promise(resolve=>release=resolve);
    if(mode==='error')throw Error('offline');
    return {ok:true,json:async()=>({available:true,age_s:.05,packet:{
      session_id:'nav',map_id:'map',boot_id:'boot',wall_time:++stamp,
      pose:[stamp,0,0],xy:[[stamp,1]],pose_age_s:.05,scan_age_s:.05}})};
  }
});
vm.runInContext(code,context);
const run=s=>vm.runInContext(s,context);
const fresh=()=>run('recordNavigationReceipt(state.robot.navigation,performance.now())');
const poll=()=>run('pollNavigationDisplay()');
(async()=>{
  fresh();
  for(let i=0;i<10;i++){clock+=100;await poll();}
  assert.equal(new Set(frames.map(f=>f.pose[0])).size,10,'10 real distinct packets per simulated second');
  assert.deepEqual(navigation.pose,[99,99,0],'display never replaces control pose');
  const navSource=fs.readFileSync(path.join(__dirname,'web/nav.js'),'utf8');
  const drawn={points:[],poses:[]};
  context.$=()=>({checked:false});context.screen=p=>[p.x,p.y];
  context.canvasFixture={save(){},restore(){},rotate(){},beginPath(){},moveTo(){},
    lineTo(){},closePath(){},fill(){},stroke(){},fillText(text){drawn.label=text},
    fillRect:(x,y)=>drawn.points.push([x,y]),translate:(x,y)=>drawn.poses.push([x,y])};
  navigation.alignment={ready:true,xy:[[999,999]]};
  vm.runInContext(navSource.slice(navSource.indexOf('function drawNavigationPose('),
    navSource.indexOf('async function navCall(')),context);
  run('drawNavigation(canvasFixture)');
  assert.deepEqual(drawn.poses,[[10,0]],'actual renderer selects fast pose');
  assert.deepEqual(drawn.points,[[9,0]],'actual renderer selects raw scan, not cached score points');
  mode='pending';const pending=poll();await poll();
  assert.equal(calls,11,'one display request in flight');
  state.id='another-map';release();await pending;
  assert.equal(frames.length,10,'late response for previous map cannot redraw');
  assert.equal(run('navigationDisplay(state.robot.navigation)'),null);
  state.id='map';mode='ok';clock+=100;fresh();await poll();
  assert.equal(frames.length,11);
  mode='pending';const slow=poll();clock+=2000;fresh();release();await slow;
  assert.equal(run('navigationDisplay(state.robot.navigation).pose'),null,
    'full HTTP delay is counted, even with a zero-age server packet');
  drawn.poses=[];drawn.points=[];run('drawNavigation(canvasFixture)');
  assert.deepEqual(drawn.poses,[[99,99]],'expired fast pose retains a labeled full-state marker');
  assert.match(drawn.label,/最后位置/);
  mode='ok';await poll();
  assert(run('navigationDisplay(state.robot.navigation).pose'));
  mode='error';await poll();clock+=2000;fresh();await poll();
  assert.equal(run('navigationDisplay(state.robot.navigation).pose'),null,
    'network failure cannot refresh old display');
  clock+=1100;mode='ok';fresh();await poll();
  navigation.current.robot_boot_id='new-boot';
  assert.equal(run('navigationDisplay(state.robot.navigation)'),null);
  navigation.current.robot_boot_id='boot';navigation.current.active=false;
  const before=calls;await poll();assert.equal(calls,before);
  navigation.current.active=true;document.hidden=true;await poll();assert.equal(calls,before);
  document.hidden=false;navigation.status_evidence.freshness='unverified';
  await poll();assert.equal(calls,before,'fresh display cannot substitute for unverified task evidence');
  navigation.status_evidence.freshness='stale';drawn.poses=[];drawn.points=[];
  run('drawNavigation(canvasFixture)');
  assert.deepEqual(drawn.poses,[[99,99]],'lost state retains a historical marker');
  assert.deepEqual(drawn.points,[],'stale scans are not painted');
  assert.match(drawn.label,/最后位置/);
  navigation.status_evidence.freshness='invalidated';drawn.poses=[];
  run('drawNavigation(canvasFixture)');assert.deepEqual(drawn.poses,[],'invalidated identity cannot draw a marker');
  console.log('PASS: 10 distinct frames/s fixture, no motion writes, no control-pose replacement, identity/age/late-response guards');
})().catch(error=>{console.error(error);process.exitCode=1;});
