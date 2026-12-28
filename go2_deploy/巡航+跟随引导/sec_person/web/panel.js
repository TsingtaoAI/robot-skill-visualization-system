'use strict';
(() => {
  const $ = id => document.getElementById(id);
  const token = new URL(location.href).searchParams.get('token') || '';
  const canvas = $('canvas'), ctx = canvas.getContext('2d');
  let displayed = null, displayedAt = 0, busy = false, targetKey = '', running = false;
  let identityEnabled = false;
  let previewEnabled = false, previewDeadline = 0;
  let source = 'depth', latestStatus = null, generation = 0, statusDeadline = 0;
  let escortEnabled = false, escortDeadline = 0, destinations = [];
  let preparing=false, enrolling=false;
  let framePending=false, frameEpoch=0;
  const url = path => { const u = new URL(path, location.href); u.searchParams.set('token', token); return u; };
  const back = new URL(location.href); back.port = '8902'; back.pathname = '/'; $('back').href = back.href;
  async function api(path, body) {
    const controller = new AbortController(), timer = setTimeout(() => controller.abort(), ['/api/stop','/api/escort/handoff'].includes(path) ? 26000 : 6000);
    try {
      const r = await fetch(path, {method: body === undefined ? 'GET' : 'POST', headers: {'X-SEC-Token': token, 'Content-Type': 'application/json'}, body: body === undefined ? undefined : JSON.stringify(body), cache: 'no-store', signal: controller.signal});
      const data = await r.json(); if (!r.ok) throw Error(data.error || '请求失败'); return data;
    } finally { clearTimeout(timer); }
  }
  function invalidate(message, preserveHandoff = false) {
    window.dispatchEvent(new CustomEvent('sec:frame', {detail:null}));
    frameEpoch++; displayed = null; $('placeholder').hidden = false; $('placeholder').textContent = message; $('people').replaceChildren();
    $('identity-status').textContent = identityEnabled ? '等待新画面，当前没有确认目标' : '目标识别未开启';
    $('identity-start').disabled = true;
    clearPreview('没有可用的新画面，建议停车');
    if (!preserveHandoff) clearEscort('当前核验信息不可用，等待新状态');
  }
  function controls() {
    const freshStatus = !document.hidden && performance.now() < statusDeadline;
    const p = latestStatus?.escort_preview;
    $('source').disabled = busy || latestStatus?.phase !== 'stopped' || escortEnabled;
    $('escort-destination').disabled = busy || escortEnabled || !destinations.length;
    $('preview-start').disabled = busy || source !== 'depth' || escortEnabled || previewEnabled ||
      !freshStatus || !identityEnabled || latestStatus?.phase !== 'running';
    $('preview-stop').disabled = busy || source !== 'depth' || !previewEnabled;
    $('clear').disabled = busy || escortEnabled;

  }
  function clearEscort(message) {
    escortDeadline = 0;
    $('escort-status').className = 'escort-status';
    $('escort-status').textContent = message;
    $('escort-detail').textContent = '当前状态不可确认；持续失联会触发停车，请查看任务状态。';
  }
  function renderEscort(p, requestedAt) {
    escortEnabled = !!p?.enabled || !!latestStatus?.reception_task?.active;
    controls();
    if (!p) { clearEscort('接待服务尚未就绪'); return; }
    if (document.hidden) { clearEscort('页面不可见，核验提示已清除'); return; }
    const labels = {
      awaiting_front:'等待客人 · 前视识别中',
      awaiting_rear:'前方已确认 · 正在交接后相机',
      eligible:'后视核验通过 · 等待后续引导',
      waiting:'等待后方客人 · 核验身份与距离',
      cancelled:'接待已结束'
    };
    const remaining = Number.isFinite(p.valid_for_ms) ? p.valid_for_ms - (performance.now()-requestedAt) : 0;
    if (p.phase === 'eligible' && (!p.enabled || p.motion_enabled !== false || p.executable !== false ||
        remaining <= 0 || remaining > 350 || source !== 'depth' || !Number.isFinite(p.distance_m))) {
      clearEscort('核验条件已过期或待确认，等待新结果'); return;
    }
    escortDeadline = p.phase === 'eligible' ? performance.now() + remaining : 0;
    $('escort-status').className = 'escort-status' + (p.phase === 'eligible' ? ' eligible' : p.phase === 'waiting' ? ' waiting' : '');
    $('escort-status').textContent = p.phase === 'awaiting_rear' && source === 'depth'
      ? (latestStatus?.fresh ? '后相机已开启 · 正在确认同一客人' : '等待后相机画面 · 正在自动恢复')
      : labels[p.phase] || '接待尚未开始';
    const destination = p.destination ? '目的地：' + p.destination.map_name + ' / ' + p.destination.name + ' · ' : '';
    const distance = source === 'depth' && Number.isFinite(p.distance_m) ? '深度 ' + p.distance_m.toFixed(2) + ' m · ' : '';
    $('escort-detail').textContent = destination + distance + (p.reason || '仅核验条件，不会控制机器狗。');
  }
  function applyStatus(s, requestedAt) {
    if (typeof s.phase === 'string') {
      latestStatus = s; running = ['starting','running','waiting','reconnecting','switching','stopping'].includes(s.phase);
      source = s.source === 'front_native' ? 'front_native' : 'depth';
      identityEnabled = !!s.identity_matching;
      statusDeadline = performance.now() + Math.max(0, 3000-(performance.now()-requestedAt));
      $('source').value = source;
      $('source-hint').textContent = source === 'front_native'
        ? '机身前视相机仅有彩色画面，不提供深度距离。停止采集后可切换。'
        : 'D435i 后视深度相机；使用转身前确认安装朝后。停止采集后可切换。';
      $('follow-preview-panel').hidden = source !== 'depth';
      $('start').disabled = running || !!s.reception_task?.active; $('stop').disabled = s.phase === 'stopped' || !!s.reception_task?.active;
    }
    if (Object.hasOwn(s, 'escort_preview')) escortEnabled = !!s.escort_preview?.enabled;
    if (Object.hasOwn(s, 'follow_preview')) renderPreview(s.follow_preview, requestedAt);
    if (Object.hasOwn(s, 'escort_preview')) renderEscort(s.escort_preview, requestedAt);
    if (s.turn?.state === 'turning' || s.turn?.state === 'settling') {
      $('escort-status').textContent = (s.turn.state === 'turning' ? '正在原地转身 · ' : '正在确认停稳 · ') + (s.turn.degrees || 0) + '° / 180°';
      $('escort-detail').textContent = '仅原地转身；完成停车后自动切换后相机。可随时点击“停止任务”。';
    } else if (s.turn?.state === 'failed') $('escort-status').textContent = '转身中止：' + s.turn.message;
    controls();
    window.dispatchEvent(new CustomEvent('sec:status',{detail:{...s, status_request_ms:performance.now()-requestedAt}}));
  }
  function clearPreview(message) {
    previewDeadline = 0;
    $('preview-status').textContent = previewEnabled ? message : '跟随预演未开启';
    $('preview-values').textContent = '仅计算建议，不发送运动指令';
  }
  function renderPreview(p, requestedAt) {
    previewEnabled = source === 'depth' && !escortEnabled && !!p?.enabled;
    $('preview-stop').disabled = !previewEnabled;
    if (!previewEnabled) { clearPreview(''); return; }
    const remaining = (p.valid_for_ms || 0) - (performance.now()-requestedAt);
    if (remaining <= 0) { clearPreview(p.valid_for_ms > 0 ? '建议已过期，建议停车' : (p.reason || '建议已过期，建议停车')); return; }
    previewDeadline = performance.now()+remaining;
    $('preview-status').textContent = p.reason + '（仅预演）';
    const distance = p.distance_m == null ? '无有效深度' : p.distance_m.toFixed(2)+' m';
    const bearing = p.bearing_deg == null ? '' : ' · 偏角 '+p.bearing_deg.toFixed(1)+'°';
    $('preview-values').textContent = distance+bearing+' · 建议前进 '+p.proposed_forward_mps.toFixed(2)+' m/s · 建议转速 '+p.proposed_yaw_rps.toFixed(2)+' rad/s';
  }
  function samples(target) {
    const key = JSON.stringify(target); if (key === targetKey) return; targetKey = key;
    if (target) $('label').value = target.label;
    $('samples').replaceChildren();
    for (const [view, label] of [['front','正面'],['side','侧面'],['back','背面']]) {
      const box = document.createElement('div'); box.className = 'sample';
      const caption = document.createElement('span'); caption.textContent = label; box.append(caption);
      if (target && target.views[view]) {
        const img = document.createElement('img'); img.alt = label + '登记样本'; const u = url('/api/sample/' + view); u.searchParams.set('v', target.updated_at); img.src = u; box.append(img);
      } else { const empty = document.createElement('span'); empty.textContent = '未登记'; box.append(empty); }
      $('samples').append(box);
    }
  }
  async function enroll(id, frame) {
    if (!enrolling || busy || escortEnabled || identityEnabled || !displayed || frame.frame_id !== displayed.frame_id || performance.now()-displayedAt > 1000) return;
    busy = true;
    try {
      const result = await api('/api/enroll', {frame_id: frame.frame_id, detection_id: id, label: $('label').value, view: $('view').value});
      samples(result.target); $('notice').textContent = '该视角已登记。请让同一个人换个朝向，再选择视角并点击人物框。';
    } catch (e) { $('notice').textContent = e.message; }
    finally { busy = false; }
  }
  canvas.addEventListener('click', event => {
    if (!displayed) return;
    const rect = canvas.getBoundingClientRect(), x = (event.clientX-rect.left)*640/rect.width, y = (event.clientY-rect.top)*480/rect.height;
    const hit = displayed.detections.filter(d => x>=d.box[0] && x<=d.box[2] && y>=d.box[1] && y<=d.box[3]);
    if (hit.length === 1) enroll(hit[0].id, displayed);
    else if (hit.length > 1) $('notice').textContent = '人物框重叠，请使用画面下方对应编号按钮。';
  });
  async function draw(frame, epoch, imageEpoch, requestedAt, frameSource) {
    const controller = new AbortController(), timer = setTimeout(() => controller.abort(), 3000);
    try {
      const r = await fetch('/api/frame?id=' + encodeURIComponent(frame.frame_id), {headers: {'X-SEC-Token':token}, cache:'no-store', signal:controller.signal});
      if (!r.ok) throw Error('画面过期，正在等待新帧');
      const bitmap = await createImageBitmap(await r.blob());
      if (document.hidden || epoch !== generation || imageEpoch !== frameEpoch || frameSource !== source || performance.now()-requestedAt > 1500 || !latestStatus?.fresh) { bitmap.close(); return; }
      ctx.drawImage(bitmap,0,0,640,480); bitmap.close();
      ctx.strokeStyle = '#f7c14d'; ctx.lineWidth = 2; ctx.font = '16px sans-serif';
      for (const d of frame.detections) {
        const matched = identityEnabled && frame.identity?.state === 'matched' && frame.identity.target_detection_id === d.id;
        ctx.strokeStyle = matched ? '#25d6a2' : '#f7c14d'; ctx.lineWidth = matched ? 4 : 2;
        const [x1,y1,x2,y2] = d.box; ctx.strokeRect(x1,y1,x2-x1,y2-y1);
        const label = (matched ? (frame.identity.confirmed_by === 'qwen_local_track' ? 'Qwen目标 ' : '目标 ') : '') + '#' + (d.id+1) + ' ' + Math.round(d.confidence*100) + '%' + (source !== 'depth' || d.distance_m == null ? '' : ' / '+d.distance_m.toFixed(2)+'m');
        ctx.fillStyle='#102d33';ctx.fillRect(x1,Math.max(0,y1-23),ctx.measureText(label).width+10,23);ctx.fillStyle='#fff';ctx.fillText(label,x1+5,Math.max(17,y1-6));
      }
      displayed = frame; displayedAt = requestedAt;
      window.dispatchEvent(new CustomEvent('sec:frame', {detail:frame})); $('placeholder').hidden = true;
      $('people').replaceChildren();
      if (enrolling && !identityEnabled && !escortEnabled) for (const d of frame.detections) { const b=document.createElement('button');b.className='secondary';b.textContent='登记人物 #'+(d.id+1);b.onclick=()=>enroll(d.id,frame);$('people').append(b); }
      const identity = identityEnabled ? frame.identity : null;
      const labels = {disabled:'目标识别未开启',unregistered:'请先登记目标',searching:'正在寻找登记目标',confirming:'发现相似人物，正在连续确认',matched:'已匹配登记目标',ambiguous:'有相似人物，暂不确认目标',lost:'目标已丢失，等待重新出现',crowded:'画面人数较多，暂不确认目标',error:'目标识别异常，请关闭后重试'};
      $('identity-status').textContent = (labels[identity?.state || 'disabled'] || '等待识别') + (identity?.similarity == null ? '' : ' · 外观相似度 ' + identity.similarity.toFixed(2));
    } finally {clearTimeout(timer);}
  }
  async function refresh() {
    if (busy || document.hidden) return;
    try {
      const requestedAt = performance.now(), epoch = generation;
      const s = await api('/api/status');
      if (document.hidden || epoch !== generation) return;
      applyStatus(s, requestedAt);
      $('identity-start').disabled = escortEnabled || identityEnabled || !s.fresh || !s.target || !s.identity_available;
      $('identity-stop').disabled = escortEnabled || !identityEnabled;
      $('label').disabled = identityEnabled; $('view').disabled = identityEnabled;
      samples(s.target);
      $('status').textContent = s.error || s.identity_error || ({stopped:'检测已停止',starting:'正在连接相机并加载 YOLO26…',running:identityEnabled ? '正在检测与匹配目标' : (enrolling?'采集登记中 · 点击人物框保存照片':'相机已连接，等待开启人物识别'),waiting:'取流延迟较高，等待新画面',switching:'正在自动切换深度相机，重新确认目标',stopping:'正在停止采集',error:'检测异常'}[s.phase] || s.phase);
      if (s.fresh && s.frame) {
        $('metrics').textContent = s.fps+' FPS · 检测 '+Math.round(s.frame.inference_ms)+' ms' + (identityEnabled ? ' · 匹配 '+Math.round(s.frame.identity?.processing_ms || 0)+' ms' : '') + ' · '+s.frame.detections.length+' 人';
        if (!framePending && (!displayed || displayed.frame_id !== s.frame.frame_id)) {
          framePending=true;
          draw(s.frame, epoch, frameEpoch, requestedAt, source).catch(()=>{
            if(epoch===generation) { invalidate('画面暂不可用，正在重试', true); }
          }).finally(()=>{framePending=false;});
        }
      } else {
        const p=s.escort_preview;
        invalidate(s.phase==='reconnecting' ? '相机连接暂不可用，正在自动重连，无需重复部署' : running ? '等待新的相机画面' : s.target ? '部署任务后自动启动相机' : '先登记客人，再部署任务', !p?.enabled || p.phase!=='eligible');
        $('metrics').textContent='无实时画面';
      }
    } catch (e) {statusDeadline=0;invalidate('人物服务状态未连接');$('status').textContent=e.message;window.dispatchEvent(new CustomEvent('sec:connection',{detail:false}));controls();}
  }
  function beginCommand() {
    busy = true; generation++; statusDeadline = 0;
    clearEscort('正在处理请求，等待新的核验结果');
    clearPreview('正在处理请求，建议停车'); controls();
    return generation;
  }
  async function command(path) {
    if (busy) return; beginCommand();
    try {await api(path,{});$('notice').textContent='';if(path!='/api/start')invalidate('检测已停止');}
    catch(e){$('notice').textContent=e.message;}finally{busy=false;controls();}
  }
  $('start').onclick=()=>command('/api/start');$('stop').onclick=()=>command('/api/stop');
  async function identityCommand(enabled) {
    if (busy) return; beginCommand();
    try {await api('/api/identity',{enabled});identityEnabled=enabled;invalidate('等待新画面');$('notice').textContent=enabled ? '目标识别已开启；开始接待前不会运动。' : '目标识别已关闭，可以修改登记。';}
    catch(e){$('notice').textContent=e.message;}finally{busy=false;controls();}
  }
  $('identity-start').onclick=()=>identityCommand(true);$('identity-stop').onclick=()=>identityCommand(false);
  async function previewCommand(enabled) {
    if (busy || (enabled && (source !== 'depth' || escortEnabled))) return; const epoch=beginCommand();
    try {
      const requestedAt=performance.now();
      const s=await api('/api/follow-preview',{enabled});
      if (epoch !== generation || document.hidden) return;
      renderPreview(s.follow_preview,requestedAt);
      $('notice').textContent=enabled ? '跟随预演已开启，机器狗不会转身或行走。' : '跟随预演已结束。';
    } catch(e) {clearPreview('预演请求失败，建议停车');$('notice').textContent=e.message;}
    finally {busy=false;controls();}
  }
  $('preview-start').onclick=()=>previewCommand(true);$('preview-stop').onclick=()=>previewCommand(false);
  $('clear').onclick=async()=>{if(busy||escortEnabled)return;beginCommand();try{await api('/api/clear',{});samples(null);$('notice').textContent='登记已清除，可以选择新的目标。';}catch(e){$('notice').textContent=e.message;}finally{busy=false;controls();}};
  $('source').onchange = async () => {
    const selected = $('source').value;
    if (busy || latestStatus?.phase !== 'stopped' || escortEnabled || !['depth','front_native'].includes(selected)) { $('source').value=source;return; }
    const epoch=beginCommand(), requestedAt=performance.now(); invalidate('正在切换相机');
    try {
      const s=await api('/api/source',{source:selected});
      if (epoch !== generation || document.hidden) return;
      applyStatus(s,requestedAt);
      $('notice').textContent='相机已选择，点击启动检测后取流；机器狗不会运动。';
    } catch(e) { $('source').value=source;$('notice').textContent=e.message; }
    finally {busy=false;controls();}
  };
  window.addEventListener('sec:destinations', event => {
    if (escortEnabled) return;
    const selected=destinations[Number($('escort-destination').value)];
    destinations=event.detail || [];
    $('escort-destination').replaceChildren();
    const empty=document.createElement('option');empty.value='';empty.textContent='请选择本次接待目的地';$('escort-destination').append(empty);
    destinations.forEach((d,i)=>{const o=document.createElement('option');o.value=String(i);o.textContent=d.map_name+' / '+d.name;$('escort-destination').append(o);});
    const previous=destinations.findIndex(d=>d.map_id===selected?.map_id && d.waypoint_id===selected?.waypoint_id);
    $('escort-destination').value=previous>=0?String(previous):destinations.length===1?'0':'';
    $('escort-destination').dispatchEvent(new Event('change')); 
    $('escort-destination-notice').textContent=destinations.length?'单个目的地可直接部署；多个目的地请加入路线并调整顺序。':'请先保存场所与航点，未保存的修改不可用于启动任务。';
    controls();
  });
  $('escort-destination').onchange=controls;
  function enrollmentMode(enabled){enrolling=enabled;displayed=null;$('enrollment-banner').hidden=!enabled;$('people').replaceChildren();}
  async function prepareCapture(){
    if(busy||escortEnabled||previewEnabled)return;
    const epoch=beginCommand();preparing=true;enrollmentMode(false);controls();
    window.dispatchEvent(new CustomEvent('sec:navigate',{detail:'task'}));
    const alive=()=>epoch===generation && preparing;
    async function call(path,body){if(!alive())throw Error('准备已取消');const result=await api(path,body);if(!alive())throw Error('准备已取消');return result;}
    try{
      let s=await call('/api/status');
      if(s.escort_preview?.enabled)throw Error('已有接待任务，请先结束');
      if(s.source!=='front_native' || s.phase==='error'){
        if(s.phase!=='stopped')s=await call('/api/stop',{});
        s=await call('/api/source',{source:'front_native'});
      }
      if(s.phase==='stopped')await call('/api/start',{});
      const deadline=performance.now()+20000;
      while(alive()){
        s=await call('/api/status');applyStatus(s,performance.now());
        if(s.phase==='error')throw Error(s.error||'相机启动失败');
        if(s.phase==='running' && s.fresh)break;
        if(performance.now()>deadline)throw Error('前相机未就绪，请检查连接后重试');
        await new Promise(resolve=>setTimeout(resolve,250));
      }
      if(!alive())return;
      if(s.identity_matching)s=await call('/api/identity',{enabled:false});enrollmentMode(true);$('capture-view-name').textContent=$('view').selectedOptions[0].textContent;
      applyStatus(s,performance.now());$('notice').textContent='采集模式：请点击画面中的客人保存照片。';
    }catch(e){if(alive())$('notice').textContent=e.message;}
    finally{if(epoch===generation){preparing=false;busy=false;controls();}}
  }
  $('capture-guest').onclick=()=>prepareCapture();
  document.querySelectorAll('[data-capture-view]').forEach(b=>b.onclick=()=>{$('view').value=b.dataset.captureView;$('capture-view-name').textContent=b.textContent;});
  $('finish-enrollment').onclick=()=>{enrollmentMode(false);$('notice').textContent='采集已结束，可准备人物识别。';};
  // Serial polling, and a separate local expiry guard even if a request hangs.
  async function loop(){await refresh();setTimeout(loop,150);}loop();
  setInterval(()=>{if(displayed && performance.now()-displayedAt>1500)invalidate('画面已过期，等待新帧');},200);
  setInterval(()=>{
    if(previewDeadline && performance.now()>=previewDeadline)clearPreview('建议已过期，建议停车');
    if(escortDeadline && performance.now()>=escortDeadline)clearEscort('核验条件已过期，等待新结果');
    if(statusDeadline && performance.now()>=statusDeadline){statusDeadline=0;window.dispatchEvent(new CustomEvent('sec:connection',{detail:false}));clearEscort('状态已过期，等待新结果');controls();}
  },100);
  document.addEventListener('visibilitychange',()=>{
    if(document.hidden){generation++;preparing=false;busy=false;enrollmentMode(false);statusDeadline=0;invalidate('页面不可见，实时核验提示已清除');controls();}
  });
})();
