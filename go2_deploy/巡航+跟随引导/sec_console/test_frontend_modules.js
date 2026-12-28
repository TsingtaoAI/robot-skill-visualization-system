// Only compare source and pure geometry/API behavior. Never connects to the app.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const api = fs.readFileSync(path.join(__dirname, 'web/api-client.js'), 'utf8');
const render = fs.readFileSync(path.join(__dirname, 'web/map-render.js'), 'utf8');
assert(api.includes("'X-SEC-Token'"));
assert(api.includes("cache:'no-store'"));
assert(render.includes("function screen("));
assert(render.includes("function world("));
const html = fs.readFileSync(path.join(__dirname, 'web/index.html'), 'utf8');
assert(html.indexOf('src="/api-client.js') < html.indexOf('src="/app.js'));
assert(html.indexOf('src="/map-render.js') < html.indexOf('src="/app.js'));
const state={grid:{w:3,h:2,resolution:.5,origin:[-1,2],data:[0,0,0,0,-1,100]},scale:3,ox:15,oy:20};
const ctx=vm.createContext({state,token:'fixture',fetch:async(_url,options)=>({ok:true,json:async()=>({body:options.body})})});
vm.runInContext(api+'\n'+render,ctx);
for(const point of [{x:-.75,y:2.25},{x:.25,y:2.75}]){
 ctx.point=point;
 const result=vm.runInContext('world(...screen(point))',ctx);
 assert(Math.abs(result.x-point.x)<1e-10&&Math.abs(result.y-point.y)<1e-10);
}
assert.equal(vm.runInContext('free({x:-.75,y:2.25})',ctx),true);
assert.equal(vm.runInContext('free({x:.25,y:2.75})',ctx),false);
(async()=>{
 const result=await vm.runInContext('api("/fixture","POST",{revision:1})',ctx);
 assert.equal(result.body,'{"revision":1}');
 console.log('PASS: extracted JS text, script order, coordinates and API body');
})().catch(error=>{console.error(error);process.exitCode=1});

// Wall clocks can differ or jump; elapsed ages must still disable stale starts.
let localMono = 1000;
const timing = vm.createContext({performance:{now:()=>localMono}, Date:{now:()=>9e15}});
vm.runInContext(fs.readFileSync(path.join(__dirname,'web/telemetry.js'),'utf8'),timing);
vm.runInContext('var n={wall_time:1000,telemetry_age_s:.2}; recordNavigationReceipt(n,600)',timing);
assert(Math.abs(vm.runInContext('navigationDataAge(n)',timing)-.6)<1e-9);
assert(Math.abs(vm.runInContext('navigationDataAge(n,999)',timing)-1.6)<1e-9);
localMono=3500;
assert(vm.runInContext('navigationDataAge(n)>3',timing));
vm.runInContext('n={wall_time:1000,telemetry_age_s:10}; recordNavigationReceipt(n,3500)',timing);
assert.equal(vm.runInContext('navigationDataAge(n)',timing),10);
vm.runInContext('n={wall_time:1000,telemetry_age_s:null}; recordNavigationReceipt(n,3500)',timing);
assert.equal(vm.runInContext('navigationDataAge(n)',timing),Infinity);
assert.equal(vm.runInContext('navigationDataAge({wall_time:1000,telemetry_age_s:0})',timing),Infinity);
console.log('PASS: cross-device clock skew, frozen data, HTTP stalls, cache restore and layer ages');
