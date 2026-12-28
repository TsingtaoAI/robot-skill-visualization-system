"use strict";
(() => {
  const byId = id => document.getElementById(id), token=new URL(location.href).searchParams.get('token')||'';
  let state={}, displayed=null, received=0, imageUrl=null, busy=false, activeAction=null, pending=null, closed=false;
  let stoppingTrial = false, previewOffline = false;
  async function api(action,body){
    const controller=new AbortController(),timer=setTimeout(()=>controller.abort(),18000);
    try{
      const r=await fetch('/api/follow/'+action,{method:body?'POST':'GET',headers:{'X-SEC-Token':token,'Content-Type':'application/json'},body:body?JSON.stringify(body):undefined,signal:controller.signal,cache:'no-store'});
      if(!r.ok){const e=await r.json();throw Error(e.error?.message||'观察请求失败');}
      return action==='preview'?r.arrayBuffer():r.json();
    }finally{clearTimeout(timer);}
  }
  function render(){
    const operation = activeAction || pending?.[0];
    const starting = operation === 'start' || state.state === 'loading';
    const trial = state.motion_trial || {};
    byId('start').textContent = starting ? '启动中…' : '启动观察';
    byId('start').disabled = !!(state.alive || operation);
    byId('stop').disabled = !state.alive || !!operation;
    byId('clear').disabled = !state.alive || !!operation || !!trial.active || state.target?.id == null;
    byId('follow-start').disabled = previewOffline || !state.alive || !!operation || !!trial.active
      || state.controller !== 'op_follower_paper' || state.target?.state !== 'visible' || !state.measurement?.valid;
    byId('follow-stop').disabled = !trial.active || stoppingTrial;
    const reason = (trial.result || trial.observation_reason || '').replace(/^stopped: /,'');
    const trialMessages = {
      operator_stopped:'跟随已停止',
      tracking:'视觉跟随中',
      no_fresh_metric_target:'已停车，等待目标的有效深度',
      invalid_depth_prediction:'已停车，等待深度恢复',
      solver_failed:'控制求解暂不可用，保持停车',
      motion_control_busy:'运动控制正在使用中。若导航定位仍在运行，请先点击「结束定位」',
      target_lost:'目标丢失，请重新选人',
      observation_ended:'观察已结束，跟随停止',
      trial_start_failed:'跟随启动失败',
      trial_exited:'跟随进程已退出'
    };
    let status = trialMessages[reason] || (trial.active ? '跟随准备中' : reason || '跟随未启动');
    if (!trial.active && state.alive && state.target?.state === 'visible' && !state.measurement?.valid) {
      const hints = {
        sparse_depth:'目标区域深度点不足，请让上半身进入画面',
        mixed_depth:'人物与背景深度混杂，请移到画面中央',
        out_of_range:'目标超出测距范围，请移到镜头前约 2 米处'
      };
      status = hints[state.measurement?.reason] || '已看到目标，正在等待有效距离';
    }
    byId('trialStatus').textContent = status;
    const observing = state.target?.id == null ? '观察中 · 等待选人' : '观察中';
    byId('state').textContent=starting?'正在启动':({observing,stopping:'释放组件中',stopped:'已释放',idle:'未启动',error:'观察异常'})[state.state]||'连接中';
    byId('people').textContent=state.target?.id==null?'未选择':`ID ${state.target.id} · ${state.target.state==='visible'?'可见':'暂不可见'}`;
    const depth = state.measurement?.optical_depth_m;
    byId('stats').textContent = state.alive && Number.isFinite(depth) ? `${depth.toFixed(2)} m` : '—';
    if(!state.alive||state.state!=='observing'){
      byId('preview').hidden=true;
      displayed=null;
    }
    if (!displayed) {
      byId('empty').hidden = false;
      byId('emptyTitle').textContent = starting ? '正在启动相机'
        : state.state === 'error' ? '相机观察异常'
        : state.alive ? '等待首帧画面' : '相机未启动';
      byId('emptyHint').textContent = starting ? '机载相机和模型加载后会显示画面'
        : state.state === 'error' ? (state.message || '请重新启动观察')
        : state.alive ? '画面出现后，点击人物框选人' : '点击「启动观察」打开相机';
      byId('previewTiming').textContent = starting || state.alive ? '正在等待相机画面' : '画面未运行';
    }
    if (previewOffline) {
      byId('previewTiming').textContent = '预览连接暂时中断，正在自动重连…';
      byId('state').textContent = '等待更新';
    }
  }
  async function action(name,track_id){
    if(activeAction||pending)return;
    byId('message').textContent = {
      start:'正在启动观察，请等待相机画面',stop:'正在结束观察',
      select:'正在选定人物',clear:'正在取消目标',
      trial_start:'正在启动视觉跟随'
    }[name];
    if(busy){pending=[name,track_id];render();return;}
    busy=true;activeAction=name;render();
    try {
      state=await api(name,{session:state.session,track_id,confirmed_clear:name==='trial_start'||undefined});
      byId('message').textContent = name === 'start' && state.alive
        ? '观察已启动，画面出现后点击人物框选人'
        : state.message || '操作已提交';
    } catch(e) {
      byId('message').textContent=(name === 'start' ? '启动观察失败：' : '操作失败：')+e.message;
    } finally {
      busy=false;activeAction=null;render();
    }
  }
  async function poll(){
    if(closed)return;
    const cycleStarted=performance.now();
    if(!busy&&!document.hidden){
      busy=true;const start=performance.now();
      try{
        const packet=new Uint8Array(await api('preview')),length=new DataView(packet.buffer).getUint32(0,true);
        if(length>packet.length-4)throw Error('预览包不完整');
        state=JSON.parse(new TextDecoder().decode(packet.slice(4,4+length)));render();
        if(packet.length>4+length&&state.alive){
          const url=URL.createObjectURL(new Blob([packet.slice(4+length)],{type:'image/jpeg'}));
          const im=new Image();im.src=url;
          try{await im.decode();if(closed){URL.revokeObjectURL(url);return;}}
          catch(e){URL.revokeObjectURL(url);throw e;}
          if(imageUrl)URL.revokeObjectURL(imageUrl);imageUrl=url;byId('preview').src=url;
          displayed=state;received=performance.now();
          const covered=state.preview_channel==='encrypted_udp'?(state.preview_transport_ms||0):0;
          displayed.display_age_s=(state.age_s||0)+Math.max(0,received-start-covered)/1000;
          byId('preview').hidden=false;byId('empty').hidden=true;
          byId('previewTiming').textContent=`画面延迟上限约 ${Math.round(displayed.display_age_s*1000)} ms · ${state.preview_missed?'本帧丢失，正在取新帧':'取图 '+Math.round(state.preview_transport_ms||0)+' ms'}`;
        }else if(state.alive){
          byId('previewTiming').textContent='等待最新预览帧；机载观察独立运行';
        }
        previewOffline=!!(state.alive && state.state==='observing' && packet.length===4+length);
      }catch(e){
        // A failed preview does not report whether an operator command succeeded.
        previewOffline=true;
      }
      finally{busy=false;render();}
      if(previewOffline && pending?.[0]==='trial_start'){
        pending=null;
        byId('message').textContent='跟随未启动，请等画面恢复后重新确认';
        render();
      }
      if(pending){const task=pending;pending=null;await action(...task);}
    }
    // Target the observation cadence, rather than adding a quarter second
    // after every network transfer. Still only one request is in flight.
    const interval = previewOffline || state.state==='loading' ? 750 : state.alive ? 125 : 1500;
    setTimeout(poll,Math.max(15,interval-(performance.now()-cycleStarted)));
  }
  byId('start').onclick=()=>action('start');byId('stop').onclick=()=>action('stop');byId('clear').onclick=()=>action('clear');
  byId('follow-start').onclick=()=>{
    if (byId('follow-start').disabled) return;
    if (window.confirm('确认已在现场，Go2 前方平坦空旷，遥控器可随时停车？确认后 Go2 会持续跟随选定人物。')) {
      action('trial_start',state.target.id);
    }
  };
  byId('follow-stop').onclick=async()=>{
    if (stoppingTrial || !state.motion_trial?.active) return;
    stoppingTrial = true;
    render();
    try {
      await api('trial_stop',{session:state.session});
      byId('message').textContent='已发送停车请求';
    } catch (error) {
      byId('message').textContent='停车请求失败，请使用遥控器停车';
    } finally {
      stoppingTrial = false;
      render();
    }
  };
  byId('preview').onclick=e=>{
    if(previewOffline||state.motion_trial?.active)return;
    if(!displayed||displayed.session!==state.session||displayed.display_age_s+(performance.now()-received)/1000>1.5){byId('message').textContent='画面已过期，请等新画面再选人';return;}
    const r=e.target.getBoundingClientRect(),x=(e.clientX-r.left)*640/r.width,y=(e.clientY-r.top)*480/r.height;
    const people=displayed.tracks.filter(t=>t.observed&&x>=t.box[0]&&x<=t.box[2]&&y>=t.box[1]&&y<=t.box[3]);
    people.sort((a,b)=>(a.box[2]-a.box[0])*(a.box[3]-a.box[1])-(b.box[2]-b.box[0])*(b.box[3]-b.box[1]));
    if(people.length)action('select',people[0].id);
  };
  window.addEventListener('pagehide',()=>{closed=true;if(imageUrl)URL.revokeObjectURL(imageUrl);});poll();
})();
