'use strict';
(() => {
 const $=id=>document.getElementById(id), token=new URL(location.href).searchParams.get('token')||'';
 let status=null, received=0, busy=false, heartbeatBusy=false, notice="";
 async function api(path,body) {
  const c=new AbortController(),timer=setTimeout(()=>c.abort(),5000);
  try {
   const r=await fetch('/api/guidance/'+path,{method:'POST',headers:{'Content-Type':'application/json','X-SEC-Token':token},body:JSON.stringify(body),signal:c.signal});
   const d=await r.json();if(!r.ok)throw Error(d.error||'引导请求失败');return d;
  } finally {clearTimeout(timer);}
 }
 function render() {
  const g=status?.guidance||{},p=status?.escort_preview||{};
  const fresh=!document.hidden&&performance.now()-received<800;
  $('guidance-start').disabled=busy||g.active||g.busy||!fresh||p.phase!=='eligible'||!p.enabled||!$('guidance-ready').checked;
  $('guidance-stop').disabled=busy||!g.active;
  $('guidance-ready').disabled=!!g.active;
  if(notice||g.message)$('guidance-status').textContent=(notice||g.message)+(g.distance_m!=null?' · 客人距离 '+g.distance_m.toFixed(2)+' m':'');
  if(!fresh&&g.active)$('guidance-status').textContent='页面监督中断，机载许可到期将停车；恢复后需重新点击开始。';
 }
 window.addEventListener('sec:status',e=>{status=e.detail;received=performance.now();render();});
 $('guidance-ready').onchange=render;
 $('guidance-start').onclick=async()=>{
  if(busy)return;notice="";busy=true;render();
  try {const g=await api('start',{rear_mount_confirmed:$('guidance-ready').checked});if(status)status.guidance=g;}
  catch(e){notice=e.message;$('guidance-status').textContent=notice;}
  finally{busy=false;render();}
 };
 $('guidance-stop').onclick=async()=>{
  try{const g=await api('stop',{});if(status)status.guidance=g;render();}
  catch(e){notice=e.message;$('guidance-status').textContent=notice;}
 };
 document.addEventListener('visibilitychange',render);
 setInterval(async()=>{
  render();
  if(heartbeatBusy||document.hidden||performance.now()-received>=800||!status?.guidance?.active)return;
  heartbeatBusy=true;
  try{await api('heartbeat',{id:status.guidance.id});}
  catch(e){$('guidance-status').textContent='页面心跳失败：'+e.message;}
  finally{heartbeatBusy=false;}
 },200);
})();
