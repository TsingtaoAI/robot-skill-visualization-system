'use strict';
function localizationMessage(n){
 const original=n.message||'先定位，再选中一个已保存的航点。';
 // Compatibility with an already-running coordinator; do not restart localization.
 if(!original.startsWith('定位未通过：雷达墙线匹配'))return original;
 const a=n.alignment||{},d=n.localization||{};
 if(Object.keys(d).length&&!d.ready)return d.message||'AMCL 定位尚未收敛';
 if((a.points||0)<60)return `定位等待：有效雷达点 ${a.points||0}，要求至少 60 个`;
 if((a.ratio||0)<.65)return `墙线匹配不足：${((a.ratio||0)*100).toFixed(0)}%，要求至少 65%`;
 if(a.median_m==null)return '正在等待雷达与地图的距离检查结果';
 if(a.median_m>.15)return `墙线距离偏差 ${(a.median_m*100).toFixed(1)} cm，要求不超过 15 cm`;
 if(!a.scan_ready)return '墙线匹配已达标；正在等待新鲜的雷达扫描与地图坐标变换';
 return '雷达与 AMCL 本帧已通过；等待连续稳定 3 秒后放行（波动会重新计时）';
}
// The map-fit score is diagnostic during accepted-goal tracking, not a second permit.
function navigationQualityText(n){
 const loc=n.localization||{},a=n.alignment||{};
 const tracking=(n.motion_enabled||n.state==='verifying')?n.tracking:null;
 const diagnostic=tracking?.geometry_diagnostic?.enforced===false;
 const ratio=Number.isFinite(a.ratio)?(a.ratio*100).toFixed(0)+'%':'暂无';
 const uncertainty=Number.isFinite(loc.std_xy_m)?` · 位置不确定性 ${(loc.std_xy_m*100).toFixed(0)} cm`:'',
       yaw=Number.isFinite(loc.std_yaw_deg)?` · 朝向不确定性 ${loc.std_yaw_deg.toFixed(1)}°`:'';
 const result=tracking?(tracking.ready?'定位数据有效':`跟踪暂停：${tracking.reason||tracking.message||'等待有效定位'}`):(a.ready?'启动定位检查通过':'等待启动定位检查');
 return `${loc.backend||'AMCL'}：${tracking?.message||loc.message||'等待数据'}${uncertainty}${yaw}${tracking?.uncertainty_diagnostic?.enforced===false?'（仅诊断，不单独停车）':''} · ${result} · 墙线${diagnostic?'诊断':'评分'} ${ratio}${diagnostic?'（不单独触发停车）':'（用于导航启动前确认）'}`;
}
function telemetryDelayHint(n){
 return n.guidance_id?'引导任务保留观测有效期检查。':'遥测延迟不等同于控制心跳失联；机载保护独立运行。';
}
let navBusy=false,navDraft=null,heartbeatBusy=false,heartbeatTarget=null,heartbeatSuppressed=false;
let navStopGeneration=0;
let speedDirty=false,speedRevision=null,speedSaving=false;
function heartbeatLinkHint(n){
 if(n.execution?.owner==='onboard'&&n.execution.run_id===n.run_id)return '；任务由机载执行，控制台断连不会中断本段导航';
 const relay=n.heartbeat_relay||{},failure=relay.last_failure,stop=n.last_stop||{};
 const active=n.motion_enabled&&['relay_error','browser_expired'].includes(relay.state);
 const recent=failure&&failure.run_id===stop.run_id&&Math.abs((stop.wall_time||0)-failure.wall_time)<5;
 if(!active&&!(recent&&/心跳/.test(n.message||'')))return '';
 const stage=active?relay.state:failure.state;
 return stage==='browser_expired'?'；浏览器→控制台心跳未及时更新':'；控制台→Go2 心跳专用连接超时或断开';
}
function navUpdate(){
 const n=state.robot?.navigation||{},active=n.current?.active,match=active&&n.map_id===state.id&&!state.live,stale=!!n.current&&navigationDataAge(n)>3,moving=n.motion_enabled,busyMotion=moving||n.state==='verifying'||n.state==='configuring'||n.starting_request,plan=n.plan,selected=state.doc.waypoints.find(p=>p.id===state.selected);
 if(heartbeatTarget&&((n.current&&n.current.id!==heartbeatTarget.session_id)||(n.run_id===heartbeatTarget.run_id&&n.motion_enabled===false)))heartbeatTarget=null;
 const recovered=active&&!stale&&!moving&&['error','stopped'].includes(n.state)&&n.alignment?.ready&&n.localization?.ready;
 $('#navBadge').textContent=stale?'数据中断':recovered?'已停车 · 定位可用':moving&&['moving','aligning'].includes(n.state)&&n.tracking?.mode==='caution'?'限速复核':({starting:'启动中',localizing:'启动定位确认',ready:'定位就绪',planned:'路线就绪',observing:'环视观察',moving:'导航中',aligning:'对准朝向',localization_wait:'定位数据／不确定性复核',correction_wait:'定位修正复核',endpoint_review:'终点定位复核',obstacle_wait:'避障等待',network_wait:'通信暂停 · 可自动恢复',network_hold:'任务已保留 · 等待确认',replanning:'重新规划',controller_resume:'恢复导航',verifying:'检查到点',configuring:'应用速度',arrived:'已到达',stopped:'已停止',error:'已停车',closed:'已结束'}[n.state]||'待定位');
 $('#navMessage').textContent=(recovered?`当前定位已恢复；上次导航已中断，请重新预览路径后点击前往。上次原因：${localizationMessage(n)}`:localizationMessage(n))+(match&&plan?` · 路径 ${plan.length_m.toFixed(2)} m`:'')+(moving&&n.distance_m!=null?` · 距目标 ${n.distance_m.toFixed(2)} m`:'')+heartbeatLinkHint(n);
 let stopInfo=$('#navStopHistory');if(!stopInfo){stopInfo=el('p','help');stopInfo.id='navStopHistory';$('#navMessage').after(stopInfo)}
 const previous=n.last_stop,retry=n.last_recoverable_stop;stopInfo.textContent=(previous?`上次任务结束于 ${new Date(previous.wall_time*1000).toLocaleTimeString()}：${previous.message}`:'')+(retry?` 临时${retry.recovery_kind==='localization'?'定位修正':'避障'}停车 ${new Date(retry.wall_time*1000).toLocaleTimeString()}：${retry.message}；本次已尝试恢复 ${n.recovery?.attempt||0} 次。`:'');
 const b=n.body||{},s=b.sport;
 $('#bodyState').textContent=s?`mode ${s.mode} / 状态字段 ${s.error_code} · 高度 ${(s.body_height*100).toFixed(0)} cm · 电量 ${b.soc??'—'}% · ${b.ready?'姿态就绪':b.inhibit||'等待状态'}${b.stand_result&&!b.ready?' · '+b.message:''}`:'启动定位后读取机身状态';
 let velocityHint=$('#navVelocity');if(!velocityHint){velocityHint=el('p','help');velocityHint.id='navVelocity';$('#bodyState').after(velocityHint)}
 const sent=b.command?.last_sent;
 velocityHint.textContent=sent&&s?`${b.active_run?'正在发送':'上次发送'}：前进 ${sent[0].toFixed(2)} m/s，转向 ${sent[2].toFixed(2)} rad/s；机身反馈：前进 ${Number(s.velocity?.[0]||0).toFixed(2)} m/s，转向 ${Number(s.yaw_speed||0).toFixed(2)} rad/s。`:'开始导航后显示指令与机身速度反馈。';
 if(n.turn?.active){const label={left:'左转',right:'右转',straight:'不转向'};velocityHint.textContent+=` 指令 ${label[n.turn.requested]}，反馈 ${label[n.turn.feedback]}。`}
 const loc=n.localization,alignment=n.alignment||{};
 const tracking=(moving||n.state==='verifying')?n.tracking:null;
 $('#navQuality').textContent=navigationQualityText(n);
 let structureInfo=$('#navStructure');if(!structureInfo){structureInfo=el('p','help');structureInfo.id='navStructure';$('#navQuality').after(structureInfo)}
 structureInfo.textContent=['occlusion_aware_v1','occlusion_weighted_v2'].includes(alignment.model)?`墙线诊断 ${(100*(alignment.ratio||0)).toFixed(1)}% · 原始匹配 ${(100*(alignment.raw_ratio||0)).toFixed(1)}% · 本次评分降低疑似遮挡权重 ${(100*(alignment.occluded_fraction||0)).toFixed(1)}% · 有效回波 ${alignment.eligible_points||0} / ${alignment.points||0} · 支持方向 ${alignment.support_sectors||0}/8。${tracking?.geometry_diagnostic?.enforced===false?'导航途中与末端不按此评分单独停车；实时障碍仍参与避障。':'启动定位仍需核对地图与雷达。'}${alignment.reason?' 评分备注：'+alignment.reason:''}`:'';
 if(tracking?.mode==='caution')$('#navQuality').textContent+=' · 暂限前进 0.15 m/s、转向 0.35 rad/s';
 let reviewInfo=$('#navEndpointReview');if(!reviewInfo){reviewInfo=el('p','help');reviewInfo.id='navEndpointReview';$('#navQuality').after(reviewInfo)}
 const er=n.endpoint_review,fmt=v=>Number.isFinite(v)?(v*100).toFixed(1)+' cm':'—';
 reviewInfo.textContent=er?.completed?`航点附近复核：位置不确定性 ${fmt(er.before_quality?.std_xy_m)} → ${fmt(er.after_quality?.std_xy_m)}；估计位置调整 ${fmt(er.estimate_shift_m)}（不代表机身实际位移）。`:er?.holding?`航点附近正在停稳复核 · 已取得 ${er.samples||0} 帧新定位；复核前不确定性 ${fmt(er.before_quality?.std_xy_m)}。`:'';
 const icp=n.icp||{},im=icp.match,icpOld=icp.wall_time&&navigationDataAge(n,icp.wall_time)>30;
 $('#previewICP').disabled=navBusy||!match||stale||busyMotion||!n.pose||icp.state==='pending'||icp.state==='refining'||n.icp_mode!=='manual_preview_only';
 $('#icpStatus').textContent=(n.icp_mode!=='manual_preview_only'?'手动对比隔离更新待部署到机器狗。':icp.message||'ICP 仅供手动对比，不修改定位，不参与自动导航。')+(im?` · 贴合误差 ${im.before_rmse_m==null?'—':(im.before_rmse_m*100).toFixed(1)} → ${im.after_rmse_m==null?'—':(im.after_rmse_m*100).toFixed(1)} cm · 候选调整 ${(im.translation_m*100).toFixed(1)} cm / ${im.rotation_deg.toFixed(1)}° · 匹配 ${(im.after_fraction*100).toFixed(0)}%`: '')+(icpOld?' · 上次结果':'');
 const settings=n.speed_settings;
 if(settings?.limits){for(const [id,key] of [['navLinear','linear_mps'],['navAngular','angular_rps']]){const range=settings.limits[key];if(range){$('#'+id).min=range[0];$('#'+id).max=range[1]}}}
 if(settings&&!speedDirty&&!speedSaving){$('#navLinear').value=settings.linear_mps.toFixed(2);$('#navAngular').value=settings.angular_rps.toFixed(2);speedRevision=settings.revision}
 for(const key of ['navLinear','navAngular'])$('#'+key).disabled=navBusy||busyMotion||speedSaving||!settings;
 $('#saveNavSpeed').disabled=navBusy||busyMotion||speedSaving||!speedDirty||!settings;
 $('#navSpeedHint').textContent=speedDirty?'有未保存的速度修改；保存后才能启动导航。':settings?`已保存：${settings.linear_mps.toFixed(2)} m/s · ${settings.angular_rps.toFixed(2)} rad/s（约 ${(settings.angular_rps*180/Math.PI).toFixed(0)}°/s）。下次导航生效，接近航点会减速。${moving&&n.applied_speeds?` 本次：${n.applied_speeds.linear_mps.toFixed(2)} m/s · ${n.applied_speeds.angular_rps.toFixed(2)} rad/s。`:''}`:'正在读取速度设置…';
 const sv=n.safety,svFresh=!!sv?.wall_time&&navigationDataAge(n,sv.wall_time)<2;
 $('#navSafetyHint').textContent=svFresh?`${sv.source==='live_lidar'?'黑色底图：全局规划；红色：实时雷达障碍；浅红：局部避障安全余量':'红色：地图障碍；青色：新增障碍；浅红：机身中心禁入区'}；橙框：机身；绿线：${moving?'当前':'上次'}局部轨迹。${n.footprint_model?` 轮廓含余量：${(n.footprint_model.length_m+2*n.footprint_model.padding_m).toFixed(2)} × ${(n.footprint_model.width_m+2*n.footprint_model.padding_m).toFixed(2)} m。`:''}`:sv?'障碍图已过期，当前显示为历史参考。':'启动定位后显示实时雷达障碍和机身轮廓。';
 $('#localize').disabled=navBusy||active||!state.id||state.live;
 $('#localize').title=active?'当前定位仍在运行；若需重新指定位置，请先点击结束定位。':'';
 $('#closeNav').disabled=navBusy||!active;
 $('#standUp').disabled=navBusy||!match||stale||busyMotion||!s||b.ready;
 $('#planNav').disabled=navBusy||!match||stale||busyMotion||state.dirty||!selected||!n.alignment?.ready;
 const blocks=[];
 if(navBusy)blocks.push('正在处理操作');
 if(!match)blocks.push('请在当前地图启动定位');
 if(stale)blocks.push('导航数据已中断');
 if(busyMotion)blocks.push(n.state==='verifying'?'正在停车核对到点':'导航正在运行或启动');
 if(speedDirty||speedSaving)blocks.push('请先保存速度设置');
 if(!settings||speedRevision!==settings.revision)blocks.push('请等待读取最新速度设置');
 if(!selected)blocks.push('请先选中航点');
 if(state.dirty)blocks.push('请先保存航点修改');
 if(match&&!b.ready)blocks.push(b.inhibit||'等待机身状态');
 if(match&&!n.alignment?.ready)blocks.push('启动前定位确认未通过，请核对机身位置与雷达');
 if(!plan||plan.goal.id!==state.selected||plan.revision!==state.doc.revision)blocks.push('请预览选中航点的路径');
 $('#startNav').disabled=blocks.length>0||plan?.mission==='patrol';$('#startNav').title=plan?.mission==='patrol'?'这是巡航首段预览，请在巡航页点击开始巡航':blocks.join('；');
 const patrol=n.patrol,routeIds=state.doc.route.waypoint_ids;
 $('#planPatrol').disabled=navBusy||!match||stale||busyMotion||state.dirty||routeIds.length<2||!n.alignment?.ready;
 const patrolBlocks=blocks.filter(x=>!['请先选中航点','请预览选中航点的路径'].includes(x));
 if(!plan||plan.revision!==state.doc.revision)patrolBlocks.push('请保存顺序并重新预览巡航首段');
 $('#startPatrol').disabled=patrolBlocks.length>0||plan?.mission!=='patrol';$('#startPatrol').title=patrolBlocks.join('；');
 if(!patrol&&patrolBlocks.length)$('#patrolStatus').title=patrolBlocks.join('；');
 $('#patrolStatus').textContent=patrol?`第 ${patrol.lap} 轮 · 航点 ${patrol.index+1}/${patrol.total}：${patrol.current_name} · ${patrol.position_only?'中间点只检查位置':'末点检查位置与指定朝向'}。${n.message||''}`:'保存顺序后预览巡航首段。';
 let hint=$('#navBlockReason');if(!hint){hint=el('p','help');hint.id='navBlockReason';hint.setAttribute('role','status');$('#startNav').after(hint)}
 hint.textContent=blocks.length?'暂不能前往：'+blocks.join('；'):'条件已满足，确认位置和路线后可点击前往。';
 $('#stopNav').disabled=!active;
 $('#stopPatrol').disabled=$('#stopNav').disabled;
 $('#stopPatrol').textContent=(patrol?.loop??state.doc.route.loop)?'终止循环巡航':'终止巡航';
 const held=n.state==='network_hold'&&n.network_recovery?.active&&n.network_recovery?.manual_required;
 $('#resumeNav').hidden=!held||stale;
 $('#resumeNav').disabled=navBusy||!match||stale||!held||!moving||state.dirty||plan?.revision!==state.doc.revision||n.status_evidence?.freshness!=='fresh';
 if(stale){
  const history=n.last_known||n;
  $('#navBadge').textContent='当前状态未知';
  $('#navMessage').textContent=((n.status_evidence?.freshness!=='fresh'&&n.status_evidence?.reason)||'导航数据已过期或工作台连接中断，等待机载状态核实')+'。不能据此确认机器狗已停车。';
   if(active)$('#navMessage').textContent+=' '+telemetryDelayHint(n);
  if(history.message)$('#navMessage').textContent+=' 历史记录：'+history.message;
  $('#bodyState').textContent='机身状态待核实';
  velocityHint.textContent='速度反馈已过期，不能确认当前运动状态。';
  $('#navQuality').textContent='定位状态待核实；历史匹配结果不代表当前定位可用。';
  structureInfo.textContent='';reviewInfo.textContent='';
  $('#icpStatus').textContent='等待新鲜定位数据；历史 ICP 结果不作为当前依据。';
  $('#patrolStatus').textContent='巡航进度待核实；未确认任务继续或结束。';
  $('#navSafetyHint').textContent='实时障碍图层已隐藏；灰色箭头仅为最后位置，当前位置与障碍状态待核实。';
 }
 if(active){$('#newScan').disabled=true;$('#resumeMap').disabled=true;$('#deleteMap').disabled=true;$('#footerStatus').textContent='墙线评分仅作途中诊断；真实心跳失联、数据中断或碰撞风险仍会停车。结束任务请点击停止'}
 if(typeof mapEditRefresh==='function')mapEditRefresh();
 if(typeof studioRefresh==='function')studioRefresh();
}
function safetyMapPoint(p,frame,sv){
 if(frame!=='sec_live_odom')return p;
 const t=sv?.map_to_odom;if(!t||t.length!==3||!t.every(Number.isFinite))return null;
 const co=Math.cos(t[2]),si=Math.sin(t[2]);return [t[0]+co*p[0]-si*p[1],t[1]+si*p[0]+co*p[1]];
}
function safetyGridCorners(sv,y,a,b){
 const co=Math.cos(sv.origin_yaw||0),si=Math.sin(sv.origin_yaw||0);
 return [[a,y],[b,y],[b,y+1],[a,y+1]].map(([x,z])=>safetyMapPoint([sv.origin[0]+sv.resolution*(co*x-si*z),sv.origin[1]+sv.resolution*(si*x+co*z)],sv.frame,sv));
}
function drawNavigationPose(c,pose,historical=false){
 if(!pose||pose.length!==3||!pose.every(Number.isFinite))return;
 const[x,y]=screen({x:pose[0],y:pose[1]});
 c.save();c.translate(x,y);c.rotate(-pose[2]);c.fillStyle=historical?'#858b90':'#db6934';
 c.strokeStyle='white';c.lineWidth=2;c.beginPath();c.moveTo(16,0);c.lineTo(-9,-9);
 c.lineTo(-5,0);c.lineTo(-9,9);c.closePath();c.fill();c.stroke();c.restore();
 if(historical){c.save();c.fillStyle='#62696f';c.font='12px sans-serif';c.textAlign='center';
  c.fillText('最后位置 · 实时状态中断',x,y+26);c.restore();}
}
function drawNavigation(c){
 if(typeof mapEdit!=='undefined'&&mapEdit)return;
 const n=state.robot?.navigation;if(state.live||!n||!n.current?.active||n.map_id!==state.id)return;
 if(navigationDataAge(n)>3){
  // Keep a clearly historical marker, never stale scan/trajectory overlays.
  if(!['invalidated','unverified','none'].includes(n.status_evidence?.freshness))drawNavigationPose(c,n.pose,true);
  return;
 }
 const sv=n.safety,show=$('#showNavSafety').checked;
 if(show&&sv?.origin){
  c.save();if(navigationDataAge(n,sv.wall_time)>2)c.globalAlpha=.35;
  for(const[key,color] of [['blocked','rgba(214,64,55,.20)'],['occupied','rgba(187,35,31,.85)'],['live_only','rgba(0,150,166,.90)']]){
   c.fillStyle=color;for(const[y,a,b] of sv[key]||[]){const corners=safetyGridCorners(sv,y,a,b);if(corners.some(p=>!p))continue;c.beginPath();corners.forEach((p,i)=>{const[x,z]=screen({x:p[0],y:p[1]});i?c.lineTo(x,z):c.moveTo(x,z)});c.closePath();c.fill()}
  }
  c.restore();
 }
 const visual=navigationDisplay(n),pose=visual?visual.pose:n.pose;
 c.fillStyle='#da7834';for(const xy of visual?visual.xy:n.alignment?.xy||[]){const[x,y]=screen({x:xy[0],y:xy[1]});c.fillRect(x-1,y-1,2,2)}
 if(show&&!n.alignment?.ready){c.save();c.strokeStyle='rgba(132,85,191,.55)';c.lineWidth=1;for(const p of n.localization?.candidates||[]){const[x,y]=screen({x:p[0],y:p[1]});c.beginPath();c.moveTo(x,y);c.lineTo(x+5*Math.cos(p[2]),y-5*Math.sin(p[2]));c.stroke()}c.restore()}
 const icp=n.icp,im=icp?.match;
 if($('#showICP').checked&&im&&icp.wall_time&&navigationDataAge(n,icp.wall_time)<30&&n.pose&&Math.hypot(n.pose[0]-im.before_pose[0],n.pose[1]-im.before_pose[1])<.25){
  c.save();for(const[key,color]of[['before_xy','#da7834'],['after_xy','#a04ccb']]){c.fillStyle=color;for(const p of im[key]||[]){const[x,y]=screen({x:p[0],y:p[1]});c.fillRect(x-1.5,y-1.5,3,3);}}c.restore();
 }
 const route=n.plan?.xy||n.last_path;
 if(route?.length){c.strokeStyle='#288ce2';c.lineWidth=3;c.setLineDash([]);c.beginPath();route.forEach((p,i)=>{const[x,y]=screen({x:p[0],y:p[1]});i?c.lineTo(x,y):c.moveTo(x,y)});c.stroke()}
 if(show&&sv){
  for(const[key,color,closed] of [['trajectory','#1f9b75',false],['footprint','#e08729',true]]){
   const points=(sv[key]||[]).map(p=>safetyMapPoint(p,sv[key+'_frame']||sv.frame,sv));if(!points.length||points.some(p=>!p))continue;c.save();c.strokeStyle=color;c.lineWidth=closed?2:3;c.setLineDash(key==='trajectory'&&!n.motion_enabled?[5,4]:[]);c.beginPath();points.forEach((p,i)=>{const[x,y]=screen({x:p[0],y:p[1]});i?c.lineTo(x,y):c.moveTo(x,y)});if(closed){c.closePath();c.fillStyle='rgba(224,135,41,.08)';c.fill()}c.stroke();c.restore();
  }
 }
 drawNavigationPose(c,pose||n.pose,!pose);
}
async function navCall(path,body){const generation=navStopGeneration;navBusy=true;navUpdate();try{const result=await api(path,'POST',body);if(['/api/navigation/start','/api/navigation/resume'].includes(path)){if(generation!==navStopGeneration)throw Error('已请求停止，忽略迟到的继续响应');heartbeatTarget={session_id:result.session_id,run_id:result.run_id};heartbeatSuppressed=false;await navHeartbeat()}return result}finally{navBusy=false;await poll();navUpdate()}}
$('#localize').onclick=async()=>{try{const hint=await api('/api/localization/hint','POST',{map_id:state.id});navDraft={...hint.initial_pose};showNavDialog()}catch(e){toast(e.message,true)}};
function navModeUpdate(){const auto=$('#navMode').value==='auto';for(const id of ['navX','navY','navYaw','pickNavPose'])$('#'+id).disabled=auto;$('#navModeHint').textContent=auto?'自动搜索整张地图，不会自动转动或行走。若候选位置分散，可遥控缓慢改变视角，或切换到粗略指定。':'点选大致位置和朝向后，AMCL 会自动修正；无需手动点得很精确。'}
$('#navMode').onchange=navModeUpdate;
function showNavDialog(){$('#navX').value=navDraft?.x??'';$('#navY').value=navDraft?.y??'';$('#navYaw').value=navDraft?.yaw==null?'':(navDraft.yaw*180/Math.PI).toFixed(1);navModeUpdate();$('#navDialog').showModal()}
$('#pickNavPose').onclick=()=>{$('#navDialog').close();navDraft={};setMode('nav_position');$('#mapHint').textContent='先点击机身当前位置，再点击机头指向的方向';toast('先点击机器狗当前位置')};
function navPick(p){if(state.mode==='nav_position'){if(!free(p)){toast('请选择白色已观测空地',true);return true}Object.assign(navDraft,p);setMode('nav_heading');$('#mapHint').textContent='点击机头所指的方向';return true}if(state.mode==='nav_heading'){if(Math.hypot(p.x-navDraft.x,p.y-navDraft.y)<.2){toast('朝向点请离当前位置稍远一些');return true}navDraft.yaw=Math.atan2(p.y-navDraft.y,p.x-navDraft.x);setMode('inspect');showNavDialog();return true}return false}
$('#navPoseForm').onsubmit=async e=>{if(e.submitter?.id!=='confirmNavPose')return;e.preventDefault();$('#navDialog').close();const mode=$('#navMode').value;try{await navCall('/api/localization/start',{map_id:state.id,localization_mode:mode,initial_pose:mode==='auto'?null:{frame:'map',x:+$('#navX').value,y:+$('#navY').value,yaw:+$('#navYaw').value*Math.PI/180}});toast('定位正在启动；等待候选位置集中、橙色雷达点与墙线对齐')}catch(e){toast(e.message,true)}};
$('#standUp').onclick=async()=>{if(!confirm('现在让机器狗起身。请确认机身上方及四周无遮挡，遥控器在手边。'))return;try{await navCall('/api/robot/stand',{});toast('起身请求已发送，请等待机身就绪')}catch(e){toast(e.message,true)}};
$('#planNav').onclick=async()=>{try{await navCall('/api/navigation/plan',{map_id:state.id,waypoint_id:state.selected,revision:state.doc.revision});toast('蓝线为规划路径，请检查机身位置与墙线是否正确')}catch(e){toast(e.message,true)}};
$('#startNav').onclick=async()=>{const n=state.robot.navigation,p=n.plan,settings=n.speed_settings;if(!p||!settings||speedDirty)return;if(!confirm(`前往“${p.goal.name}”？\n请确认橙色机身位置和雷达墙线正确，蓝色路径前方可通行，遥控器在手边。\n前进上限 ${settings.linear_mps} m/s，转向上限 ${settings.angular_rps} rad/s。保持页面打开；可随时点击顶部“停止当前任务”。`))return;try{await navCall('/api/navigation/start',{map_id:state.id,plan_id:p.id,revision:state.doc.revision,speed_revision:speedRevision,icp_apply:false});toast('单航点导航已启动')}catch(e){toast(e.message,true)}};
for(const id of ['navLinear','navAngular'])$('#'+id).oninput=()=>{speedDirty=true;navUpdate()};
$('#saveNavSpeed').onclick=async()=>{if(!$('#navLinear').reportValidity()||!$('#navAngular').reportValidity())return;speedSaving=true;navUpdate();try{const saved=await api('/api/navigation/settings','PUT',{revision:speedRevision,linear_mps:Number($('#navLinear').value),angular_rps:Number($('#navAngular').value)});speedDirty=false;speedRevision=saved.revision;state.robot.navigation.speed_settings=saved;toast('速度已保存，下次点击前往航点时生效')}catch(e){toast(e.message,true)}finally{speedSaving=false;await poll();navUpdate()}};
$('#planPatrol').onclick=async()=>{try{await navCall('/api/patrol/plan',{map_id:state.id,revision:state.doc.revision});toast('巡航首段已规划，后续到点后自动规划')}catch(e){toast(e.message,true)}};
$('#startPatrol').onclick=async()=>{const n=state.robot.navigation,p=n.plan,settings=n.speed_settings;if(!p||p.mission!=='patrol'||!settings||speedDirty)return;if(!confirm(`开始按已保存顺序巡航？共 ${n.patrol?.total||0} 点${n.patrol?.loop?'，循环运行直至你停止':'，执行一轮'}。\n中间点忽略保存的朝向，最后一点调整朝向。请确认定位正确、区域可通行、遥控器在手边，并保持页面打开。`))return;try{await navCall('/api/navigation/start',{map_id:state.id,plan_id:p.id,revision:state.doc.revision,speed_revision:speedRevision,icp_apply:false});toast('巡航已启动')}catch(e){toast(e.message,true)}};
$('#resumeNav').onclick=async()=>{
 const n=state.robot?.navigation,p=n?.plan,r=n?.network_recovery;
 if($('#resumeNav').disabled||!p||!r)return;
 const body={session_id:n.current.id,map_id:n.map_id,run_id:n.run_id,pause_id:r.pause_id,plan_id:p.id,revision:p.revision};
 if(!confirm(`继续前往“${p.goal.name}”？请确认现场安全、定位正确。程序将先保持停车复核，通过后重新规划并继续原任务。`))return;
 try{await navCall('/api/navigation/resume',body);toast('已请求复核；通过后继续原任务')}catch(e){toast(e.message,true)}
};
async function stopNavigation(){navStopGeneration++;heartbeatSuppressed=true;heartbeatTarget=null;try{await api('/api/navigation/stop','POST',{});toast('停车请求已发送');await poll()}catch(e){toast('停车请求未送达，请用遥控器停车：'+e.message,true)}}
$('#stopNav').onclick=$('#stopPatrol').onclick=stopNavigation;
$('#closeNav').onclick=async()=>{navStopGeneration++;heartbeatSuppressed=true;heartbeatTarget=null;try{await navCall('/api/localization/stop',{});toast('结束定位请求已发送，尚未确认机载进程结束')}catch(e){toast(e.message,true)}};
// This deadline is independent of long-running navigation/inspection API calls.
const HEARTBEAT_TIMEOUT_MS=1200;
let heartbeatSequence=0,heartbeatLastTick=0,heartbeatPendingGap=0,heartbeatLastRtt=null,heartbeatLastError=null;
async function sendNavigationHeartbeat(body){
 const controller=new AbortController();
 let timeout;
 const expired=new Promise((_,reject)=>{timeout=setTimeout(()=>{controller.abort();reject(Error('心跳请求超时'))},HEARTBEAT_TIMEOUT_MS)});
 const request=(async()=>{
  const response=await fetch('/api/navigation/heartbeat',{method:'POST',headers:{'X-SEC-Token':token,'Content-Type':'application/json'},body:JSON.stringify(body),cache:'no-store',signal:controller.signal});
  const data=await response.json();
  if(!response.ok)throw Error(data.error?.message||'心跳请求失败 '+response.status);
  return data;
 })();
 try{return await Promise.race([request,expired])}finally{clearTimeout(timeout)}
}
async function navHeartbeat(){
 const now=performance.now(),gap=heartbeatLastTick?now-heartbeatLastTick:0;
 heartbeatLastTick=now;heartbeatPendingGap=Math.max(heartbeatPendingGap,gap);
 const n=state.robot?.navigation,target=heartbeatTarget||(n?.motion_enabled&&n.current?{session_id:n.current.id,run_id:n.run_id}:null);
 if(heartbeatBusy||heartbeatSuppressed||!target)return;
 if(n?.execution?.owner==='onboard'&&n.execution.run_id===target.run_id&&n.current?.id===target.session_id)return;
 heartbeatBusy=true;
 const started=performance.now(),reportedGap=heartbeatPendingGap;heartbeatPendingGap=0;
 try{
  await sendNavigationHeartbeat({...target,view_fresh:!!n&&n.current?.id===target.session_id&&n.run_id===target.run_id&&navigationDataAge(n)<=3,client:{sequence:++heartbeatSequence,tick_gap_ms:Math.round(reportedGap),previous_rtt_ms:heartbeatLastRtt,previous_error:heartbeatLastError,visibility:document.visibilityState}});
  heartbeatLastError=null;
 }catch(e){
  heartbeatLastError=e.name==='AbortError'?'心跳请求超时':e.message;
  if(!heartbeatSuppressed)$('#navMessage').textContent=n?.execution?.owner==='onboard'&&n.execution.run_id===target.run_id?'控制台连接暂不可用；已下发任务由机载继续执行，等待状态更新':'心跳发送失败：'+heartbeatLastError+'；未恢复连接时将自动停车';
 }finally{
  heartbeatLastRtt=Math.round(performance.now()-started);
  heartbeatBusy=false;
 }
}
$('#showNavSafety').onchange=draw;$('#showICP').onchange=draw;
$('#previewICP').onclick=async()=>{try{await navCall('/api/localization/icp',{});toast('ICP 对比已开始，请让机器狗站定')}catch(e){toast(e.message,true)}};
setInterval(navHeartbeat,600);
navUpdate();
