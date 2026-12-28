// No browser, HTTP, motion commands, or third-party packages required.
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const source=fs.readFileSync(process.argv[2] || require('node:path').join(__dirname,'web','nav.js'),'utf8');
const start=source.indexOf('// This deadline is independent');
const end=source.indexOf("$('#showNavSafety').onchange",start);
assert(start>=0&&end>start);
let timers=[],bodies=[],clock=1000;
const ctx=vm.createContext({AbortController,performance:{now:()=>clock},document:{visibilityState:'visible'},token:'test',
 state:{robot:{navigation:{motion_enabled:true,current:{id:'session'},run_id:'run'}}},
 heartbeatTarget:null,heartbeatBusy:false,heartbeatSuppressed:false,$:()=>({textContent:''}),navigationDataAge:()=>.1,
 setTimeout:(fn,ms)=>{assert.equal(ms,1200);timers.push(fn);return timers.length},clearTimeout:()=>{},
 fetch:(_url,options)=>{bodies.push(JSON.parse(options.body));return new Promise(()=>{})}});
vm.runInContext(source.slice(start,end),ctx);
(async()=>{
 const stuck=vm.runInContext('navHeartbeat()',ctx);
 assert.equal(ctx.heartbeatBusy,true);
 clock+=1200;timers.shift()();await stuck;
 assert.equal(ctx.heartbeatBusy,false,'timeout must release busy guard even if fetch never settles');
 ctx.fetch=async(_url,options)=>{bodies.push(JSON.parse(options.body));return {ok:true,json:async()=>({ok:true})}};
 clock+=600;await vm.runInContext('navHeartbeat()',ctx);
 assert.equal(ctx.heartbeatBusy,false);
 assert.equal(bodies.length,2);
 assert.equal(bodies[1].client.previous_error,'心跳请求超时');
 assert.equal(bodies[1].client.previous_rtt_ms,1200);
 assert.equal(bodies[1].view_fresh,true);
 ctx.navigationDataAge=()=>Infinity;await vm.runInContext('navHeartbeat()',ctx);
 assert.equal(bodies[2].view_fresh,false,'lost display must not attest a live observer');
 ctx.heartbeatSuppressed=true;await vm.runInContext('navHeartbeat()',ctx);
 assert.equal(bodies.length,3,'stop must suppress subsequent renewal');
 ctx.heartbeatSuppressed=false;
 ctx.state.robot.navigation.execution={owner:'onboard',run_id:'run'};
 await vm.runInContext('navHeartbeat()',ctx);
 assert.equal(bodies.length,3,'robot-owned runs need no browser renewal even with stale telemetry');
 ctx.state.robot.navigation.execution.run_id='old';
 await vm.runInContext('navHeartbeat()',ctx);
 assert.equal(bodies.length,4,'an old execution owner cannot change a different run contract');
 console.log('PASS: hanging request recovers; diagnostics retained; stop suppresses heartbeat');
})().catch(e=>{console.error(e);process.exitCode=1});
