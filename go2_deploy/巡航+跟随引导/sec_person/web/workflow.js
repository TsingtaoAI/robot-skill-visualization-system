'use strict';
// Presentation only: existing panel owns camera/task commands and status polling.
(() => {
  const $=id=>document.getElementById(id);
  let state=null, config={ready:false}, cloud=null, connected=false;
  function view(name) {
    if(!['task','setup','guest','settings'].includes(name))name='task';
    document.querySelectorAll('[data-page]').forEach(el=>{el.hidden=el.dataset.page!==name;});
    document.querySelectorAll('.nav-item').forEach(el=>{
      const selected=el.dataset.view===name;el.classList.toggle('active',selected);
      if(selected)el.setAttribute('aria-current','page');else el.removeAttribute('aria-current');
    });
    history.replaceState(null,'','#'+name);
  }
  document.querySelectorAll('[data-view]').forEach(el=>el.addEventListener('click',()=>view(el.dataset.view)));
  window.addEventListener('sec:navigate',e=>view(e.detail));
  function render() {
    const active=state?.escort_preview?.enabled||state?.reception_task?.active, target=state?.target;
    $('connection-state').textContent=connected?'工作台已连接':'工作台未连接';
    $('connection-state').classList.toggle('online',connected);
    $('summary-map').textContent=(active?state.escort_preview?.destination?.map_name||config.mapName:config.mapName)||'尚未配置';
    $('configuration-editor').disabled=!!active;
    $('summary-wait').textContent=config.waitName||'尚未配置';
    $('summary-guest').textContent=target?.label||'尚未登记';
    $('guest-name').textContent=target?.label||'尚未登记客人';
    $('guest-summary').textContent=target?'已登记 '+Object.keys(target.views||{}).length+' 个视角；接待期间保持这些样本不变。':'至少登记一个清晰视角即可开始识别。';
    $('summary-recognition').textContent=cloud?.enabled?(cloud.automatic?'本地跟踪 + 自动 Qwen':'本地跟踪 · Qwen 手动'):'本地外观识别';
    if(cloud?.assist?.reason)$('summary-recognition').textContent+=' · '+cloud.assist.reason;
    $('camera-name').textContent=!connected?'状态未知':state?.phase==='stopped'?'相机未启动':state?.source==='front_native'?'机身前视相机':'后视深度相机';
    const task=state?.reception_task||{};
    const labels={idle:'待部署',preparing:'正在准备',to_waiting:'前往等待点',preparing_front:'打开前相机',front:'等待客人',greeting:'问候客人',turning:'正在转身',rear:'后视核验',guiding:'正在引导',guest_wait:'等候客人跟上',introducing:'到点介绍',arrived:'接待完成',stopped:'已停止'};
    $('mission-badge').textContent=!connected?'状态未知':labels[task.phase]||'待部署';
    const stages=['waiting','front','greeting','turn','rear','guide'];
    const stage={preparing:'waiting',to_waiting:'waiting',preparing_front:'waiting',front:'front',greeting:'greeting',turning:'turn',rear:'rear',guiding:'guide',guest_wait:'guide',introducing:'guide'}[task.phase];
    document.querySelectorAll('#task-progress [data-stage]').forEach(el=>{
      el.classList.toggle('current',!!(connected&&task.active&&el.dataset.stage===stage));
      el.classList.toggle('done',!!(connected&&(task.phase==='arrived'||(task.active&&stages.indexOf(el.dataset.stage)<stages.indexOf(stage)))));
    });
    $('capture-guest').disabled=!connected||!!active;
  }
  window.addEventListener('sec:status',e=>{state=e.detail;connected=true;render();});
  window.addEventListener('sec:connection',e=>{connected=e.detail;render();});
  window.addEventListener('sec:configuration',e=>{config=e.detail;render();});
  window.addEventListener('sec:qwen',e=>{cloud=e.detail;render();});
  view(location.hash.slice(1));render();
})();
