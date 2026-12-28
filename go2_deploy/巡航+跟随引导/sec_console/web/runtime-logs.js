/* Read-only log drawer. Never starts/stops a task or participates in heartbeat. */
(() => {
  'use strict';
  const q = id => document.getElementById(id);
  const panel = q('runtimeLogPanel'), output = q('runtimeLogOutput');
  let busy = false, paused = false, timer = null, lastText = '', generation = 0;
  function options(select, values, first) {
    const old = select.value;
    const nodes = [new Option(first, '')];
    for (const item of values) nodes.push(new Option(item.label, item.id));
    select.replaceChildren(...nodes);
    if ([...select.options].some(o => o.value === old)) select.value = old;
  }
  function time(t) {
    return t ? new Date(t * 1000).toLocaleString('zh-CN', {hour12:false}) : '—';
  }
  async function refresh() {
    if (busy || panel.hidden || paused) return;
    busy = true;
    const version = generation;
    const request = {session_id:q('runtimeLogSession').value || null,
      run_id:q('runtimeLogRun').value || null, source:q('runtimeLogSource').value, compact:true};
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 5000);
    try {
      const r = await fetch('/api/runtime-logs/query', {method:'POST',
        headers:{'Content-Type':'application/json','X-SEC-Token':token},
        body:JSON.stringify(request), signal:controller.signal, cache:'no-store'});
      const d = await r.json();
      if (!r.ok) throw Error(d.error?.message || '读取失败');
      if (version !== generation || panel.hidden) return;
      options(q('runtimeLogSession'), d.sessions.map(s => ({id:s.id,
        label:time(s.modified)+' · '+s.id})), '跟随当前定位会话');
      options(q('runtimeLogRun'), d.runs.map(s => ({id:s.id,
        label:time(s.started_at)+' · '+(s.goal || '导航任务')+' · '+s.result+' ['+s.id.slice(0,8)+']'})), '整个会话 / 所有任务');
      const raw = request.source !== 'events';
      lastText = raw ? d.text : d.timeline.map(e => '['+time(e.time)+'] '+
        (e.run_id ? '['+e.run_id.slice(0,8)+'] ' : '')+e.text).join('\n');
      output.textContent = lastText || '等待日志同步。尚未执行的动作不会产生运行输出。';
      const incomplete = Object.values(d.archive.files || {}).some(f => f.copied < f.total);
      q('runtimeLogStatus').textContent = (d.error || (incomplete ? '正在补齐历史日志' : '自动更新 · 每 3 秒'))+
        ' · 上次同步 '+time(d.last_sync);
      q('runtimeLogNote').textContent = d.note;
      if (q('runtimeLogScroll').checked) output.scrollTop = output.scrollHeight;
    } catch(e) {
      if (version === generation) q('runtimeLogStatus').textContent = '读取暂时中断，保留已有内容，稍后自动重试。'+(e.name === 'AbortError' ? '' : e.message);
    } finally { clearTimeout(timeout); busy = false; }
  }
  q('openRuntimeLogs').onclick = () => {
    panel.hidden = false; q('openRuntimeLogs').setAttribute('aria-expanded','true');
    refresh(); if (!timer) timer = setInterval(refresh, 3000);
  };
  q('closeRuntimeLogs').onclick = () => {
    panel.hidden = true; generation++; clearInterval(timer); timer=null;
    q('openRuntimeLogs').setAttribute('aria-expanded','false'); q('openRuntimeLogs').focus();
  };
  q('runtimeLogPause').onclick = () => {
    paused = !paused; q('runtimeLogPause').textContent = paused ? '继续更新' : '暂停滚动更新';
    if (paused) q('runtimeLogStatus').textContent = '显示已暂停；后台继续保存日志'; else refresh();
  };
  for (const id of ['runtimeLogSession','runtimeLogRun','runtimeLogSource']) q(id).onchange = () => {
    generation++;
    if (id === 'runtimeLogSession') q('runtimeLogRun').replaceChildren(new Option('整个会话 / 所有任务',''));
    paused=false; q('runtimeLogPause').textContent='暂停滚动更新'; refresh();
  };
  q('runtimeLogExport').onclick = () => {
    const url = URL.createObjectURL(new Blob([lastText], {type:'text/plain;charset=utf-8'}));
    const a=document.createElement('a'); a.href=url;
    a.download='运行日志_'+(q('runtimeLogRun').value || q('runtimeLogSession').value || '当前')+'.txt';
    a.click(); setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  panel.addEventListener('keydown', e => {if(e.key==='Escape')q('closeRuntimeLogs').click();});
})();

// Floating window placement is browser-only; no navigation requests are made.
(() => {
  'use strict';
  const panel = document.getElementById('runtimeLogPanel');
  const handle = panel.querySelector('.runtime-log-heading');
  const storageKey = 'sec.runtimeLogs.position.v1';
  let position = null, drag = null;
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey));
    if (Number.isFinite(saved?.x) && Number.isFinite(saved?.y)) position = saved;
  } catch (_) { /* Storage can be disabled by the browser. */ }
  handle.title = '拖动标题栏移动窗口；聚焦标题栏后也可使用方向键';
  handle.tabIndex = 0;
  handle.setAttribute('aria-label', '日志窗口标题栏，可拖动或用方向键移动');
  function place(x, y) {
    const rect = panel.getBoundingClientRect(), margin = 8;
    position = {
      x: Math.max(margin, Math.min(x, window.innerWidth - rect.width - margin)),
      y: Math.max(margin, Math.min(y, window.innerHeight - rect.height - margin)),
    };
    Object.assign(panel.style, {left:position.x+'px', top:position.y+'px', right:'auto', bottom:'auto'});
  }
  function save() {
    try { localStorage.setItem(storageKey, JSON.stringify(position)); } catch (_) {}
  }
  handle.addEventListener('pointerdown', e => {
    if (!e.isPrimary || e.button !== 0 || e.target.closest('button,select,input,a')) return;
    const rect = panel.getBoundingClientRect();
    drag = {id:e.pointerId, dx:e.clientX-rect.left, dy:e.clientY-rect.top};
    handle.setPointerCapture(e.pointerId);
    panel.classList.add('is-dragging');
    e.preventDefault();
  });
  handle.addEventListener('pointermove', e => {
    if (drag && drag.id === e.pointerId) place(e.clientX-drag.dx, e.clientY-drag.dy);
  });
  function finish(e) {
    if (!drag || drag.id !== e.pointerId) return;
    drag = null; panel.classList.remove('is-dragging'); save();
    if (handle.hasPointerCapture(e.pointerId)) handle.releasePointerCapture(e.pointerId);
  }
  for (const event of ['pointerup','pointercancel','lostpointercapture']) handle.addEventListener(event, finish);
  handle.addEventListener('keydown', e => {
    if (e.target !== handle || !['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(e.key)) return;
    const rect = panel.getBoundingClientRect(), step = e.shiftKey ? 40 : 10;
    place(rect.left + (e.key==='ArrowRight'?step:e.key==='ArrowLeft'?-step:0),
      rect.top + (e.key==='ArrowDown'?step:e.key==='ArrowUp'?-step:0));
    save(); e.preventDefault(); e.stopPropagation();
  });
  document.getElementById('openRuntimeLogs').addEventListener('click', () => {
    if (position) place(position.x, position.y);
  });
  window.addEventListener('resize', () => {
    if (!panel.hidden && position) {place(position.x, position.y); save();}
  });
})();
