const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {JSDOM}=require('jsdom');
(async()=>{
 const dom=new JSDOM(fs.readFileSync(path.join(__dirname,'web/panel.html'),'utf8'),{url:'http://localhost:8910/?token=test',runScripts:'outside-only'}),w=dom.window,$=id=>w.document.getElementById(id),calls=[],published=[];
 w.HTMLCanvasElement.prototype.getContext=()=>({clearRect(){},drawImage(){},putImageData(){},createImageData(a,b){return {data:new Uint8ClampedArray(a*b*4)};},beginPath(){},arc(){},fill(){},fillText(){}});
 w.AbortController=AbortController;w.setTimeout=()=>1;w.clearTimeout=()=>{};
 let cfg={enabled:false,has_key:false,busy:false,base_url:'',model:''},saved={version:0,plan:null};
 const points=[{map_id:'a',map_name:'大厅',revision:3,waypoint_id:'w',name:'入口',x:0,y:0,yaw:0},{map_id:'a',map_name:'大厅',revision:3,waypoint_id:'d',name:'展台',x:1,y:1,yaw:0},{map_id:'b',map_name:'会议室',revision:4,waypoint_id:'b1',name:'座位',x:1,y:1,yaw:0}];
 w.fetch=async(url,opt={})=>{
  const body=opt.body?JSON.parse(opt.body):null;calls.push({url,body});let result={};
  if(url==='/api/qwen/status')result=cfg;
  else if(url==='/api/qwen/config'){assert.equal(opt.headers['X-SEC-Token'],'test');cfg={...body,has_key:!!body.api_key,busy:false};delete cfg.api_key;result=cfg;}
  else if(url==='/api/qwen/test'||url==='/api/qwen/review')result={...cfg,busy:true,job:{state:'running'}};
  else if(url==='/api/escort/destinations')result={destinations:points};
  else if(url.startsWith('/api/reception/grid?'))result={w:4,h:4,origin:[0,0],resolution:1,data:Array(16).fill(0)};
  else if(url==='/api/reception'){if(body)saved={version:saved.version+1,plan:body};result=saved;}
  else if(url==='/api/reception/introductions')result={enabled:body?.enabled||false};
  else throw Error('unexpected '+url);
  return {ok:true,json:async()=>structuredClone(result)};
 };
 w.addEventListener('sec:destinations',e=>published.push(e.detail));
 w.eval(fs.readFileSync(path.join(__dirname,'web/reception.js'),'utf8'));
 async function flush(){for(let i=0;i<8;i++)await new Promise(r=>setImmediate(r));}
 await flush();assert.equal(calls.filter(c=>c.url.includes('/qwen/test')).length,0);
 $('reception-load').click();await flush();assert.equal($('reception-map').options.length,3);
 $('reception-map').value='a';$('reception-map').dispatchEvent(new w.Event('change'));await flush();
 assert.equal($('reception-wait').options.length,3);assert.equal($('reception-stops').children.length,2);
 $('reception-wait').value='w';$('reception-wait').dispatchEvent(new w.Event('change'));
 const row=$('reception-stops').children[1],check=row.querySelector('input'),text=row.querySelector('textarea');check.checked=true;check.dispatchEvent(new w.Event('change'));text.value='<script>这是展台介绍</script>';text.dispatchEvent(new w.Event('input'));
 assert.equal(published.at(-1).length,0,'unsaved draft must not be startable');
 $('introduction-on').click();await flush();assert.match($('introduction-status').textContent,/先保存/);
 assert.equal(calls.filter(c=>c.url==='/api/reception/introductions'&&c.body).length,0);
 $('reception-save').click();await flush();assert.equal(saved.plan.map_id,'a');assert.equal(saved.plan.waiting_id,'w');assert.equal(saved.plan.stops[0].introduction,text.value);assert.equal(published.at(-1).length,1);assert.equal(published.at(-1)[0].waypoint_id,'d');
 $('introduction-on').click();await flush();assert.match($('introduction-status').textContent,/已启用/);
 $('reception-map').value='b';$('reception-map').dispatchEvent(new w.Event('change'));await flush();assert.equal($('reception-stops').children.length,1);assert.equal(published.at(-1).length,0);assert.equal($('reception-wait').value,'');
 $('qwen-key').value='test-secret-do-not-display';$('qwen-enabled').checked=true;$('qwen-save').click();await flush();
 assert.equal($('qwen-key').value,'');assert.equal(w.localStorage.length,0);assert.ok(!$('qwen-status').textContent.includes('test-secret'));assert.equal($('qwen-test').disabled,false);
 const frame={frame_id:'frame-123',detections:[{id:2}]};w.dispatchEvent(new w.CustomEvent('sec:frame',{detail:frame}));$('qwen-person').value='2';$('qwen-person').dispatchEvent(new w.Event('change'));assert.equal($('qwen-review').disabled,false);
 $('qwen-review').click();await flush();assert.deepEqual(calls.find(c=>c.url==='/api/qwen/review').body,{frame_id:'frame-123',detection_id:2});
 w.dispatchEvent(new w.CustomEvent('sec:frame',{detail:null}));assert.equal($('qwen-review').disabled,true);
 assert.ok(calls.every(c=>!c.url.startsWith('/api/nav')&&!c.url.includes('/say')));
 dom.window.close();console.log('Reception workflow UI: map isolation, save, intro activation, secret handling and explicit frame review passed');
})().catch(e=>{console.error(e);process.exitCode=1;});
