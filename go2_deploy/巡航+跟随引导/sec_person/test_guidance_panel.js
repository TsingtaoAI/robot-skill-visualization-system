const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {JSDOM}=require('jsdom');
(async()=>{
 const d=new JSDOM('<button id=guidance-start></button><button id=guidance-stop></button><input id=guidance-ready type=checkbox><p id=guidance-status></p>',{url:'http://localhost:8910/?token=test',runScripts:'outside-only'}),w=d.window;
 let hidden=false,now=100,interval;const calls=[],$=id=>w.document.getElementById(id);
 Object.defineProperty(w.document,'hidden',{get:()=>hidden});Object.defineProperty(w.performance,'now',{value:()=>now});
 w.AbortController=AbortController;w.setInterval=fn=>{interval=fn;};w.setTimeout=()=>1;w.clearTimeout=()=>{};
 w.fetch=async(p,o)=>{calls.push({p,b:JSON.parse(o.body)});return {ok:true,json:async()=>({id:'new',active:true,phase:'planning',message:'规划中'})};};
 assert(!fs.readFileSync(path.join(__dirname,'web/panel.html'),'utf8').includes('/guidance.js?'),'reception never loads legacy motion UI');
 w.eval(fs.readFileSync(path.join(__dirname,'web/guidance.js'),'utf8'));
 assert.equal(calls.length,0,'loading never starts motion');
 const state={escort_preview:{enabled:true,phase:'eligible'},guidance:{active:false,phase:'idle'}};
 function publish(){w.dispatchEvent(new w.CustomEvent('sec:status',{detail:state}));}
 publish();assert($('guidance-start').disabled,'mount confirmation required');
 $('guidance-ready').checked=true;$('guidance-ready').onchange();assert(!$('guidance-start').disabled);
 await $('guidance-start').onclick();assert.equal(calls[0].p,'/api/guidance/start');assert(calls[0].b.rear_mount_confirmed);
 await interval();assert.equal(calls.at(-1).p,'/api/guidance/heartbeat');assert.equal(calls.at(-1).b.id,'new');
 const count=calls.length;hidden=true;await interval();assert.equal(calls.length,count,'hidden page never renews');
 hidden=false;now=1100;await interval();assert.equal(calls.length,count,'stale status never renews');
 assert($('guidance-start').disabled);
 d.window.close();console.log('guidance UI: explicit start, mount confirmation, bound heartbeat, hidden/stale fail closed OK');
})().catch(e=>{console.error(e);process.exit(1);});
