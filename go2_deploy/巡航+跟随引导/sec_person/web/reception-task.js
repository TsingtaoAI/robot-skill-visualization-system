'use strict';
(() => {
 const $=id=>document.getElementById(id), token=new URL(location.href).searchParams.get('token')||'';
 let state=null, config={ready:false}, points=[], route=[], received=-Infinity, busy=false, notice='', routeSignature='';
 const selected=()=>points[$('escort-destination').value]||null;
 const same=(a,b)=>a.map_id===b.map_id&&a.waypoint_id===b.waypoint_id;
 const chosen=()=>route.length?route:(selected()?[selected()]:[]);
 const editable=()=>!busy&&!state?.reception_task?.active&&!state?.reception_task?.busy&&config.ready&&!config.dirty;
 async function api(path,body){
  const c=new AbortController(),timer=setTimeout(()=>c.abort(),path==='heartbeat'?1000:15000);
  try{const r=await fetch('/api/reception-task/'+path,{method:'POST',headers:{'X-SEC-Token':token,'Content-Type':'application/json'},body:JSON.stringify(body),signal:c.signal});const d=await r.json();if(!r.ok)throw Error(d.error||'接待请求失败');return d;}finally{clearTimeout(timer);}
 }
 function render(){
  const t=state?.reception_task||{}, fresh=!document.hidden&&performance.now()-received<2500;
  const locked=!!(t.active||t.busy), stops=locked&&t.route?.length?t.route:chosen(), edit=editable(), point=selected();
  $('deploy-reception').disabled=busy||locked||!fresh||!config.ready||config.dirty||!state?.target||!chosen().length;
  $('deploy-reception').textContent='部署任务'+(chosen().length?' · '+chosen().length+' 个目的地':'');
  $('route-add').disabled=!edit||!point||route.some(p=>same(p,point));
  $('route-all').disabled=!edit||!points.length||points.every(p=>route.some(r=>same(p,r)));
  $('route-clear').disabled=!edit||!stops.length;
  $('route-empty').hidden=stops.length>0;
  $('route-progress').textContent=locked?'当前第 '+((t.stop_index||0)+1)+' / '+stops.length+' 站 · 已完成 '+(t.completed_count||0)+' 站':t.phase==='arrived'?'上次任务已完成 '+(t.completed_count||0)+' 站':'按下列顺序引导；每站介绍播完后自动继续。';
  // Keep DOM nodes stable between status polls so keyboard focus is retained.
  const signature=JSON.stringify([stops,edit,locked,t.stop_index,t.completed_count]);
  if(signature!==routeSignature){
   routeSignature=signature;$('reception-route').replaceChildren();
   stops.forEach((p,index)=>{
    const li=document.createElement('li'),label=document.createElement('span');
    const suffix=locked?(index<(t.completed_count||0)?' · 已完成':index===(t.stop_index||0)?' · 当前':''):'';
    label.textContent=(index+1)+'. '+(p.name||p.waypoint_id)+suffix;li.append(label);
    if(!locked){
     const actions=document.createElement('div');actions.className='route-actions';
     for(const [action,text,disabled] of [['up','上移',index===0],['down','下移',index===stops.length-1],['remove','移除',false]]){
      const button=document.createElement('button');button.type='button';button.className='secondary';button.textContent=text;
      button.dataset.action=action;button.setAttribute('aria-label',text+' '+(p.name||p.waypoint_id));button.disabled=!edit||disabled;
      button.onclick=()=>{if(!editable())return;route=[...chosen()];if(action==='remove')route.splice(index,1);else{const next=index+(action==='up'?-1:1);[route[index],route[next]]=[route[next],route[index]];}if(!route.length)$('escort-destination').value='';render();};
      actions.append(button);
     }
     li.append(actions);
    }
    $('reception-route').append(li);
   });
  }
  $('stop-reception-task').disabled=!t.active&&!t.busy;
  $('reception-task-status').textContent=notice||t.message||'先启动所选地图定位并核对位置，再部署接待任务。';
  if(!notice&&t.active&&t.phase==='rear'&&state?.source==='depth'&&!state.fresh)
    $('reception-task-status').textContent='正在等待后相机画面，恢复后将自动核验客人，无需重新部署。';
  if(t.active&&!fresh)$('reception-task-status').textContent='画面状态暂未刷新；接待由后台执行，恢复页面后同步进度。';
 }
 window.addEventListener('sec:status',e=>{state=e.detail;received=performance.now()-Math.max(0,Number(state.status_request_ms)||0);render();});
 window.addEventListener('sec:configuration',e=>{config=e.detail;render();});
 window.addEventListener('sec:destinations',e=>{points=e.detail;if(points.length)route=route.map(r=>points.find(p=>same(r,p))).filter(Boolean);render();});
 $('escort-destination').addEventListener('change',render);
 $('route-add').onclick=()=>{if(!editable()||!selected())return;const p=selected();if(!route.some(r=>same(r,p)))route.push(p);render();};
 $('route-all').onclick=()=>{if(!editable())return;for(const p of points)if(!route.some(r=>same(r,p)))route.push(p);render();};
 $('route-clear').onclick=()=>{if(!editable())return;route=[];$('escort-destination').value='';render();};
 $('deploy-reception').onclick=async()=>{
  if(busy||$('deploy-reception').disabled)return;busy=true;notice='';render();
  try{const task=await api('start',{rear_mount_confirmed:true,reception_version:config.version,waypoint_ids:chosen().map(p=>p.waypoint_id)});if(state)state.reception_task=task;}
  catch(e){notice=e.message;}finally{busy=false;render();}
 };
 $('stop-reception-task').onclick=async()=>{
  try{const task=await api('stop',{});if(state)state.reception_task=task;notice='已取消完整接待任务；请核对停车状态。';}
  catch(e){notice='停止请求失败：'+e.message;}render();
 };
 setInterval(render,200);
})();
