(() => {
  'use strict';
  const q=id=>document.getElementById(id), panel=q('connectionPanel');
  let timer=null, pending=false;
  async function refresh() {
    if(panel.hidden)return;
    try {
      const d=await api('/api/connection');
      q('connectionCurrent').textContent=d.robot_ip||'尚未配置';
      q('connectionLink').textContent=d.connected?'机器狗通信正常':'等待机器狗连接';
      if(!q('connectionAddress').value)q('connectionAddress').value=d.robot_ip||'';
      q('connectionResult').textContent=d.job.message||'点击“检测连接”，检查热点和 Go2 的 SSH 通信。';
      q('connectionBoot').textContent=d.job.hotspot_first===true?'已设置开机优先连接热点':
        d.job.hotspot_first===false?'尚未安装开机优先热点设置':'检测连接后显示 Go2 的开机联网设置';
      q('connectionCheck').disabled=pending||d.busy||!d.supported;
      q('connectionApply').disabled=pending||d.busy||!d.supported;
    } catch (_) {q('connectionResult').textContent='控制台正在重连；窗口将自动重试。若持续失败，请检查 Ubuntu 是否运行。';}
  }
  q('openConnection').onclick=()=>{panel.hidden=false;refresh();if(!timer)timer=setInterval(refresh,3000);};
  q('closeConnection').onclick=()=>{panel.hidden=true;clearInterval(timer);timer=null;};
  async function run(action) {
    pending=true;q('connectionCheck').disabled=q('connectionApply').disabled=true;
    q('connectionResult').textContent='正在检测，请稍候…';
    try {await api('/api/connection','POST',{action,address:q('connectionAddress').value.trim()});}
    catch(e){q('connectionResult').textContent=e.message;pending=false;return;}
    pending=false;refresh();
  }
  q('connectionCheck').onclick=()=>run('check');
  q('connectionApply').onclick=()=>run('apply');
})();
