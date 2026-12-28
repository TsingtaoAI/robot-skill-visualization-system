const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const nodes={},calls=[],events={};
for(const id of ['start','stop','clear','state','people','stats','trialStatus','follow-start','follow-stop','preview','empty','emptyTitle','emptyHint','message','previewTiming'])nodes[id]={hidden:false};
let resolvePreview;
function packet(state,jpeg=false){const raw=Buffer.from(JSON.stringify(state)),b=Buffer.alloc(4+raw.length+(jpeg?2:0));b.writeUInt32LE(raw.length);raw.copy(b,4);if(jpeg)b.writeUInt16BE(0xffd8,4+raw.length);return b.buffer.slice(b.byteOffset,b.byteOffset+b.length);}
const ctx={document:{getElementById:id=>nodes[id],hidden:false},location:{href:'http://workstation:8902/follow?token=fixture'},URL,AbortController,
 TextDecoder,Uint8Array,DataView,performance,Blob,setTimeout:()=>1,clearTimeout(){},window:{addEventListener(n,f){events[n]=f}},
 fetch:async(path,options)=>{calls.push({path,options});if(path.endsWith('preview'))return await new Promise(resolve=>{resolvePreview=()=>resolve({ok:true,arrayBuffer:async()=>packet({session:'a'.repeat(32),alive:false,state:'idle',robot_pose:[0,0,0],trail:[{xy:[.4,0],segment:0}]})});});return {ok:true,json:async()=>({session:'a'.repeat(32),alive:!path.endsWith('stop'),state:path.endsWith('stop')?'stopped':'loading',robot_pose:[0,0,0],trail:[{xy:[.4,0],segment:0},{xy:[.8,0],segment:0}]})};}};
(async()=>{
 vm.runInNewContext(fs.readFileSync(__dirname+'/sec_console/web/follow-observation.js','utf8'),ctx);
 assert.deepEqual(calls.map(c=>c.options.method),['GET']);
 nodes.start.onclick(); // Click during a poll must be queued rather than silently dropped.
 assert.equal(nodes.start.textContent,'启动中…');
 assert.equal(nodes.start.disabled,true);
 assert.equal(nodes.emptyTitle.textContent,'正在启动相机');
 assert.equal(calls.length,1,'Feedback appears before the pending preview returns');
 resolvePreview();for(let i=0;i<6;i++)await new Promise(setImmediate);
 assert.deepEqual(calls.map(c=>c.path),['/api/follow/preview','/api/follow/start']);
 assert.equal(nodes.stop.disabled,false);
 assert.match(nodes.message.textContent,/点击人物框/);
 await nodes.stop.onclick();assert.equal(nodes.start.disabled,false);
 assert.equal(JSON.parse(calls.at(-1).options.body).session,'a'.repeat(32));
 assert(calls.every(c=>c.options.headers['X-SEC-Token']==='fixture'));
 assert(!calls.some(c=>/turn|execute|trial_start/.test(c.path)));
 assert.equal(nodes['follow-start'].disabled,true,'No motion without a selected, measured target');
 events.pagehide();console.log('PASS: opening the paper follow page is read-only; observation uses scoped controls');
 let nextPoll,finishRequest;
 const live={session:'b'.repeat(32),state:'observing',alive:true,controller:'op_follower_paper',
   target:{id:0,state:'visible'},measurement:{valid:true,optical_depth_m:2.169},motion_trial:{active:false}};
 const frame=(s=live,jpeg=true)=>({ok:true,arrayBuffer:async()=>packet(s,jpeg)});
 const failed={ok:false,status:503,json:async()=>({error:{message:'timeout'}})};
 const requests=[];
 const recovery={...ctx,Image:class{async decode(){}},window:{...ctx.window,confirm:()=>true},
   setTimeout(fn){if(fn.name==='poll')nextPoll=fn;return 1;},
   fetch(path,options){requests.push(options.method+' '+path);return new Promise(resolve=>{finishRequest=resolve;});}};
 vm.runInNewContext(fs.readFileSync(__dirname+'/sec_console/web/follow-observation.js','utf8'),recovery);
 finishRequest(frame());await new Promise(setImmediate);
 assert.equal(nodes['follow-start'].disabled,false);
 assert.equal(nodes.stats.textContent,'2.17 m');
 const inFlight=nextPoll();
 nodes['follow-start'].onclick();
 finishRequest(failed);await inFlight;
 assert.equal(nodes['follow-start'].disabled,true);
 assert.match(nodes.previewTiming.textContent,/自动重连/);
 assert.match(nodes.message.textContent,/跟随未启动/);
 async function pollWith(response){const p=nextPoll();finishRequest(response);await p;}
 await pollWith(frame(live,false));
 assert.equal(nodes['follow-start'].disabled,true,'A status-only reply is not a new picture');
 await pollWith(frame());
 assert.doesNotMatch(nodes.previewTiming.textContent,/中断|重连/);
 assert.equal(nodes['follow-start'].disabled,false);
 assert.match(nodes.message.textContent,/跟随未启动/,'Keep the operator action outcome separate');
 await pollWith(frame({...live,motion_trial:{active:true}}));
 nodes.message.textContent='停车请求失败，请使用遥控器停车';
 await pollWith(failed);
 assert.equal(nodes['follow-stop'].disabled,false);
 await pollWith(frame({...live,motion_trial:{active:true}}));
 assert.match(nodes.message.textContent,/停车请求失败/);
 assert(requests.every(r=>r==='GET /api/follow/preview'));
 events.pagehide();console.log('PASS: 503 recovery preserves stop controls and never replays a motion request');
})().catch(e=>{console.error(e);process.exitCode=1});
