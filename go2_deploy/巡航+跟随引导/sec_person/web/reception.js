'use strict';
(() => {
 const $=id=>document.getElementById(id), token=new URL(location.href).searchParams.get('token')||'';
 let catalog=[], points=[], draft=new Map(), version=0, grid=null, mapEpoch=0, editVersion=0, dirty=false, loaded=false, frame=null, qwenBusy=false, saving=false;
 const voice=new URL(location.href);voice.port='8904';voice.pathname='/';$('voice-link').href=voice.href;
 async function api(path,body){
  const c=new AbortController(),timer=setTimeout(()=>c.abort(),7000);
  try{const r=await fetch(path,{method:body===undefined?'GET':'POST',headers:{'X-SEC-Token':token,'Content-Type':'application/json'},body:body===undefined?undefined:JSON.stringify(body),cache:'no-store',signal:c.signal});const d=await r.json();if(!r.ok)throw Error(d.error||'请求失败');return d;}finally{clearTimeout(timer);}
 }
 function option(select,value,text){const o=document.createElement('option');o.value=value;o.textContent=text;select.append(o);}
 function publish(){
  const selected=points.filter(p=>draft.get(p.waypoint_id)?.selected),wait=points.find(p=>p.waypoint_id===$('reception-wait').value);
  const ready=loaded&&!dirty&&!!wait&&selected.length>0;
  window.dispatchEvent(new CustomEvent('sec:configuration',{detail:{ready,dirty,version,mapName:points[0]?.map_name||'',waitName:wait?.name||''}}));
  window.dispatchEvent(new CustomEvent('sec:destinations',{detail:ready?selected:[]}));
 }
 function markDirty(){editVersion++;dirty=true;$('reception-notice').textContent='配置有未保存的修改；已启用的介绍仍使用上次启用的版本。';publish();paint();}
 function rows(){
  $('reception-stops').replaceChildren();
  for(const p of points){
   const row=document.createElement('div');row.className='reception-stop'+(draft.get(p.waypoint_id)?.selected?' selected':'');const label=document.createElement('label');label.className='inline-check';
   const check=document.createElement('input');check.type='checkbox';check.checked=!!draft.get(p.waypoint_id)?.selected;
   label.append(check,document.createTextNode(p.name));row.append(label);
   const text=document.createElement('textarea');text.maxLength=180;text.rows=2;text.placeholder='到达该航点后播报的介绍（最多 180 字，可留空）';text.value=draft.get(p.waypoint_id)?.introduction||'';text.setAttribute('aria-label',p.name+'的到点介绍');row.append(text);
   const count=document.createElement('small');count.textContent=text.value.length+'/180 字';row.append(count);
   const update=()=>{row.classList.toggle('selected',check.checked);draft.set(p.waypoint_id,{selected:check.checked,introduction:text.value});count.textContent=text.value.length+'/180 字';markDirty();};
   check.onchange=update;text.oninput=update;$('reception-stops').append(row);
  }
 }
 function locationOf(p){if(!grid)return null;return [(p.x-grid.origin[0])/grid.resolution,(grid.h-(p.y-grid.origin[1])/grid.resolution)];}
 function paint(){
  const c=$('reception-map-canvas'),ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);if(!grid)return;
  const bg=document.createElement('canvas');bg.width=grid.w;bg.height=grid.h;const b=bg.getContext('2d'),im=b.createImageData(grid.w,grid.h);
  for(let y=0;y<grid.h;y++)for(let x=0;x<grid.w;x++){const value=grid.data[(grid.h-1-y)*grid.w+x],i=(y*grid.w+x)*4;const shade=value<0?202:value>=50?48:249;im.data[i]=shade;im.data[i+1]=shade;im.data[i+2]=shade;im.data[i+3]=255;}b.putImageData(im,0,0);
  const scale=Math.min(c.width/grid.w,c.height/grid.h),ox=(c.width-grid.w*scale)/2,oy=(c.height-grid.h*scale)/2;
  ctx.drawImage(bg,ox,oy,grid.w*scale,grid.h*scale);
  for(const p of points){const [x,y]=locationOf(p);ctx.fillStyle=p.waypoint_id===$('reception-wait').value?'#cf7b23':draft.get(p.waypoint_id)?.selected?'#167b70':'#657b83';ctx.beginPath();ctx.arc(ox+x*scale,oy+y*scale,7,0,Math.PI*2);ctx.fill();ctx.font='12px sans-serif';ctx.fillStyle='#153e42';ctx.fillText(p.name,ox+x*scale+9,oy+y*scale-8);}
 }
 async function chooseMap(saved=null){
  const epoch=++mapEpoch,mid=$('reception-map').value;points=catalog.filter(p=>p.map_id===mid);draft=new Map();grid=null;
  $('reception-wait').replaceChildren();option($('reception-wait'),'','请选择等待点');points.forEach(p=>option($('reception-wait'),p.waypoint_id,p.name));$('reception-wait').disabled=!points.length;
  if(saved&&saved.map_id===mid&&points[0]?.revision===saved.revision){$('reception-wait').value=saved.waiting_id;for(const p of saved.stops)draft.set(p.waypoint_id,{selected:true,introduction:p.introduction});}
  else if(saved){$('reception-notice').textContent='保存配置对应的地图或航点版本已变化，请重新选择。';dirty=true;}
  rows();publish();paint();if(!mid)return;
  try{const g=await api('/api/reception/grid?map_id='+encodeURIComponent(mid));if(epoch!==mapEpoch)return;
   if(!Number.isSafeInteger(g.w)||!Number.isSafeInteger(g.h)||g.w<1||g.h<1||g.w*g.h>1000000||!Array.isArray(g.data)||g.data.length!==g.w*g.h||!Number.isFinite(g.resolution)||g.resolution<=0||!Array.isArray(g.origin)||!g.origin.slice(0,2).every(Number.isFinite))throw Error('地图规格无效或过大');grid=g;paint();$('reception-map-note').textContent='橙色为等待点，绿色为已选目的地。';
  }catch(e){if(epoch===mapEpoch)$('reception-map-note').textContent='地图预览不可用：'+e.message+'；仍可使用航点列表选择。';}
 }
 $('reception-map').onchange=()=>{markDirty();chooseMap();};$('reception-wait').onchange=markDirty;
 $('reception-map-canvas').onclick=e=>{
  if(!grid||$('configuration-editor').disabled)return;const c=e.currentTarget,r=c.getBoundingClientRect(),x=(e.clientX-r.left)*c.width/r.width,y=(e.clientY-r.top)*c.height/r.height;
  const scale=Math.min(c.width/grid.w,c.height/grid.h),ox=(c.width-grid.w*scale)/2,oy=(c.height-grid.h*scale)/2;
  const hits=points.map(p=>{const [px,py]=locationOf(p);return {p,d:Math.hypot(x-ox-px*scale,y-oy-py*scale)};}).filter(v=>v.d<18).sort((a,b)=>a.d-b.d);if(!hits.length)return;
  const p=hits[0].p;if($('reception-map-mode').value==='wait')$('reception-wait').value=p.waypoint_id;
  else{const old=draft.get(p.waypoint_id)||{};draft.set(p.waypoint_id,{selected:!old.selected,introduction:old.introduction||''});rows();}markDirty();
 };
 $('reception-load').onclick=async()=>{
  if(saving)return;saving=true;loaded=false;publish();$('reception-load').disabled=true;
  try{const [data,saved]=await Promise.all([api('/api/escort/destinations'),api('/api/reception')]);catalog=data.destinations;version=saved.version;dirty=false;loaded=true;
   $('reception-map').replaceChildren();option($('reception-map'),'','请选择接客场所地图');const maps=new Map(catalog.map(p=>[p.map_id,p.map_name]));for(const [id,name]of maps)option($('reception-map'),id,name);
   if(saved.plan)$('reception-map').value=saved.plan.map_id;
   $('reception-notice').textContent=saved.plan?'已加载保存的接待配置。':'请选择地图、等待点和目的地。';await chooseMap(saved.plan);
  }catch(e){$('reception-notice').textContent=e.message;}finally{saving=false;$('reception-load').disabled=false;}
 };
 $('reception-save').onclick=async()=>{
  if(saving)return;const submittedVersion=editVersion;saving=true;$('reception-save').disabled=true;
  try{const stops=points.filter(p=>draft.get(p.waypoint_id)?.selected).map(p=>({waypoint_id:p.waypoint_id,introduction:draft.get(p.waypoint_id).introduction}));
   const result=await api('/api/reception',{version,map_id:$('reception-map').value,revision:points[0]?.revision,waiting_id:$('reception-wait').value,stops});version=result.version;dirty=editVersion!==submittedVersion;publish();$('reception-notice').textContent=dirty?'保存期间又有修改，请再次保存。':'接待配置已保存；狗不会移动。修改介绍后需重新点击“启用到点介绍”。';
  }catch(e){$('reception-notice').textContent=e.message;}finally{saving=false;$('reception-save').disabled=false;}
 };
 function voiceState(s){$('introduction-status').textContent=s.enabled?'到点介绍已启用 · 仅在所选地图、航点版本一致且确认到点时播报。':'到点介绍已停用；保存的文字保留。';}
 for(const [id,enabled]of [['introduction-on',true],['introduction-off',false]])$(id).onclick=async()=>{
  if(enabled&&dirty){$('introduction-status').textContent='请先保存当前修改，再启用到点介绍。';return;}
  $(id).disabled=true;try{voiceState(await api('/api/reception/introductions',{enabled}));}catch(e){$('introduction-status').textContent=e.message;}finally{$(id).disabled=false;}
 };
 function qwenState(s,fill=false){
  window.dispatchEvent(new CustomEvent('sec:qwen',{detail:s}));
  qwenBusy=!!s.busy;$('qwen-test').disabled=qwenBusy||!s.enabled;$('qwen-review').disabled=qwenBusy||!s.enabled||!frame||$('qwen-person').value==='';
  if(fill){$('qwen-enabled').checked=s.enabled;$('qwen-auto').checked=s.automatic!==false;if(s.base_url)$('qwen-base').value=s.base_url;if(s.model)$('qwen-model').value=s.model;}
  $('qwen-key').placeholder=s.has_key?'密钥已保存；留空保留，不回显':'尚未配置 API Key';
  $('qwen-status').textContent=(s.enabled?(s.automatic?'自动复核已启用（开启人物识别后生效）':'仅手动复核'):'云端调用未启用')+' · '+(s.has_key?'密钥已保存':'未配置密钥')+(qwenBusy?' · 正在处理…':'');
  const j=s.job;if(j?.state==='done'){$('qwen-result').textContent=j.kind==='test'?'连接与视觉返回格式验证成功（仅用灰色测试图）。':({'consistent':'外观一致','inconsistent':'外观不一致','uncertain':'无法判断'}[j.result.verdict]||'未确认')+'：'+j.result.reason+(j.kind==='auto'?' · 仅在当前人物连续跟踪有效时推动交接；查看画面绿框。':' · 手动诊断结果；自动交接请启用自动复核。');}
  else if(j?.message)$('qwen-result').textContent=j.message;
  else if(j?.state==='running')$('qwen-result').textContent='Qwen 正在审核当前人物，实时画面继续更新…';
  else if(!j)$('qwen-result').textContent='尚无审核结果；自动复核开启后按需调用。';
  if(j){
   const camera=j.source==='depth'?'后视':j.source==='front_native'?'前视':'测试';
   const when=j.submitted_at?new Date(j.submitted_at*1000).toLocaleTimeString():'';
   $('qwen-result').textContent=camera+'复核 '+when+' · '+$('qwen-result').textContent;
   if(j.state==='discarded'&&j.previous_result)$('qwen-result').textContent+='；原返回：'+({'consistent':'外观一致','inconsistent':'外观不一致','uncertain':'无法判断'}[j.previous_result.verdict]||'未确认');
  }
  if(s.assist)$('qwen-status').textContent+=' · '+(s.assist.source==='depth'?'后视：':'前视：')+s.assist.reason;
 }
 $('qwen-save').onclick=async()=>{const b=$('qwen-save');b.disabled=true;try{qwenState(await api('/api/qwen/config',{enabled:$('qwen-enabled').checked,automatic:$('qwen-auto').checked,base_url:$('qwen-base').value,model:$('qwen-model').value,api_key:$('qwen-key').value,clear_key:$('qwen-clear-key').checked}),true);$('qwen-clear-key').checked=false;$('qwen-result').textContent='配置已保存；自动复核仅在开启人物识别后按需上传裁剪图。';}catch(e){$('qwen-status').textContent=e.message;}finally{$('qwen-key').value='';b.disabled=false;}};
 async function submit(path,body){try{qwenState(await api(path,body));$('qwen-result').textContent='正在等待云端复核；检测画面继续更新。';}catch(e){$('qwen-result').textContent=e.message;}}
 $('qwen-test').onclick=()=>submit('/api/qwen/test',{});
 $('qwen-review').onclick=()=>{if(frame&&$('qwen-person').value!=='')submit('/api/qwen/review',{frame_id:frame.frame_id,detection_id:Number($('qwen-person').value)});};
 window.addEventListener('sec:frame',e=>{frame=e.detail;const selected=$('qwen-person').value;$('qwen-person').replaceChildren();option($('qwen-person'),'','请选择要复核的人物');for(const d of frame?.detections||[])option($('qwen-person'),String(d.id),'人物 #'+(d.id+1));$('qwen-person').value=selected;$('qwen-review').disabled=qwenBusy||!$('qwen-enabled').checked||!frame||$('qwen-person').value==='';});
 $('qwen-person').onchange=()=>{$('qwen-review').disabled=qwenBusy||!$('qwen-enabled').checked||!frame||$('qwen-person').value==='';};
 async function poll(first=false){try{qwenState(await api('/api/qwen/status'),first);}catch(e){$('qwen-status').textContent=e.message;}setTimeout(()=>poll(),2000);}poll(true);
 $('reception-load').click();
 api('/api/reception/introductions').then(voiceState).catch(()=>{});
})();
