"use strict";
// Each hop measures elapsed time on its own clock; never subtract host clocks.
let navigationReceipt = null;
let consoleReachable = null;
function consoleStatusFresh() {
  return consoleReachable === true && navigationReceipt &&
    performance.now() - navigationReceipt.received <= 3000;
}
function refreshConnectionDisplay() {
  const b = state.robot || {}, fresh = consoleStatusFresh();
  const localAge = navigationReceipt
    ? Math.max(0, performance.now() - navigationReceipt.received) / 1000 + navigationReceipt.roundTrip_s : Infinity;
  const sshFresh = Number.isFinite(b.connection_age_s) && b.connection_age_s + localAge <= 20;
  $("#sshDot").classList.toggle("online", !!fresh && sshFresh && b.connected === true);
  $("#sshState").replaceChildren(
    document.createTextNode(!fresh ? "工作台连接中断或待核实" : !sshFresh || b.connected == null
      ? "Go2 连接待核实" : b.connected ? "Go2 SSH 可达" : "Go2 暂未连接"),
    el("small", "", !fresh ? "无法确认 Go2 当前状态" : "连接状态与地图定位分别检查"),
  );
}
function mappingStatusStale(b) {
  const elapsed = navigationReceipt
    ? Math.max(0, performance.now() - navigationReceipt.received) / 1000 + navigationReceipt.roundTrip_s : Infinity;
  return !consoleStatusFresh() ||
    (b.mapping_status_evidence && b.mapping_status_evidence.freshness !== "fresh") ||
    !Number.isFinite(b.snapshot_age_s) || !Number.isFinite(b.backend_age_s) ||
    b.snapshot_age_s + b.backend_age_s + elapsed > 4 ||
    !Number.isFinite(b.snapshot?.cloud_age_s) || b.snapshot.cloud_age_s + elapsed > 3;
}
function refreshStalledMappingDisplay() {
  const b = state.robot;
  if (!b || !["starting","mapping","stopping","saving","localizing","awaiting_confirmation","resuming"].includes(b.current?.phase) || !mappingStatusStale(b)) return;
  $("#sessionState").textContent = "采集状态待核实";
  $("#sessionMessage").textContent = "仅保留最后的建图记录，当前采集和定位状态待核实。";
  $("#confirmResume").disabled = true;
  $("#relocalizeResume").disabled = true;
  if (state.live) $("#mapTag").textContent = "历史建图画面 · 当前位姿和扫描待核实";
}
function recordNavigationReceipt(snapshot, requestStarted) {
  consoleReachable = true;
  const received = performance.now();
  const age = snapshot?.telemetry_age_s;
  navigationReceipt = {
    snapshot, received, roundTrip_s: Math.max(0, received - requestStarted) / 1000,
    age: Number.isFinite(age) && age >= 0
      ? age + Math.max(0, received - requestStarted) / 1000
      : Infinity,
  };
}
function navigationDataAge(snapshot, stamp = snapshot?.wall_time) {
  if (!consoleStatusFresh() || (snapshot?.status_evidence && snapshot.status_evidence.freshness !== "fresh")) return Infinity;
  const receipt = navigationReceipt;
  if (!receipt || receipt.snapshot !== snapshot ||
      !Number.isFinite(snapshot?.wall_time) || !Number.isFinite(stamp)) return Infinity;
  const layerAge = snapshot.wall_time - stamp;
  if (layerAge < -0.5) return Infinity;
  return receipt.age + Math.max(0, performance.now() - receipt.received) / 1000
    + Math.max(0, layerAge);
}
let pollBusy = false;
// This cache is canvas-only. It never replaces navigation.pose, readiness,
// status evidence or the browser's motion lease.
let displayReceipt = null, displayBusy = false, displayRetryAt = 0;
function displayContext(n) {
  return !state.live && n?.current?.active && n.map_id === state.id &&
    navigationDataAge(n) <= 3 && n.current.robot_boot_id;
}
function navigationDisplay(n) {
  const r = displayReceipt, p = r?.packet;
  if (!displayContext(n) || !p || p.session_id !== n.current.id ||
      p.map_id !== state.id || p.boot_id !== n.current.robot_boot_id) return null;
  const age = r.age + Math.max(0, performance.now()-r.received)/1000;
  const finiteAge = a => Number.isFinite(a) && a >= 0 && age+a <= 1.5;
  // Once the fast channel is known, stale components disappear instead of
  // silently falling back to slower, possibly older scoring points.
  return {pose: finiteAge(p.pose_age_s) ? p.pose : null,
          xy: finiteAge(p.scan_age_s) ? p.xy : []};
}
async function pollNavigationDisplay() {
  const n = state.robot?.navigation;
  if (!displayContext(n) || document.hidden) { displayReceipt = null; return; }
  if (displayBusy || performance.now() < displayRetryAt) return;
  displayBusy = true;
  const started = performance.now(), session = n.current.id, map = state.id,
    boot = n.current.robot_boot_id, controller = new AbortController(),
    timer = setTimeout(() => controller.abort(), 1000);
  try {
    const response = await fetch('/api/navigation/display', {
      headers:{'X-SEC-Token':token}, cache:'no-store', signal:controller.signal
    });
    if (!response.ok) throw Error('display unavailable');
    const result = await response.json(), current = state.robot?.navigation;
    if (!displayContext(current) || current.current.id !== session ||
        state.id !== map || current.current.robot_boot_id !== boot) return;
    const p = result.packet, received = performance.now();
    if (!result.available || !p || p.session_id !== session || p.map_id !== map ||
        p.boot_id !== boot || !Number.isFinite(result.age_s) || result.age_s < 0) {
      displayRetryAt = received + 1000;
      return;
    }
    const changed = !displayReceipt || displayReceipt.packet.wall_time !== p.wall_time;
    displayReceipt = {packet:p, received, age:result.age_s+(received-started)/1000};
    if (changed) draw();
  } catch (_) {
    displayRetryAt = performance.now()+1000;
    // Retain the timestamp so repeated failures cannot make old data fresh.
  } finally {
    clearTimeout(timer);
    displayBusy = false;
  }
}
async function poll() {
  // Keep evidence aging during a stalled request without rendering the old
  // snapshot again before every normally completed refresh.
  if (pollBusy) {
    refreshConnectionDisplay();
    refreshStalledMappingDisplay();
    if (typeof navUpdate === "function") navUpdate();
    draw();
    return;
  }
  pollBusy = true;
  try {
    const requestStarted = performance.now();
    let b = await api("/api/status");
    recordNavigationReceipt(b.navigation, requestStarted);
    state.robot = b;
    let current = b.current,
      phase = current?.phase,
      op = b.operation,
      busy = op?.state === "running",
      active = [
        "starting",
        "mapping",
        "stopping",
        "saving",
        "localizing",
        "awaiting_confirmation",
        "resuming",
      ].includes(phase),
      canSave = current && !["saved", "stopped_without_map"].includes(phase);
    refreshConnectionDisplay();
    $("#newScan").disabled = busy || active;
    $("#stopScan").disabled = busy || !canSave;
    $("#liveView").hidden = !b.snapshot?.source_frames;
    let badge = $("#sessionState"),
      message = $("#sessionMessage"),
      snap = b.snapshot || {},
      stale =
        active &&
        mappingStatusStale(b);
    badge.className =
      "status-badge" +
      (phase === "mapping" && !stale ? " running" : "") +
      (op?.state === "failed" || stale ? " error" : "");
    badge.textContent = stale
      ? "数据更新中断"
      : {
          starting: "正在启动",
          mapping: "扫图中",
          stopping: "正在停止",
          saving: "正在保存",
          saved: "已停止并保存",
          stopped: "采集已停止",
          localizing: "续扫定位检查",
          awaiting_confirmation: "等待确认墙线对齐",
          resuming: "正在切换到续扫",
          stopped_without_map: "已取消采集",
        }[phase] || "未启动扫图";
    message.textContent = busy
      ? op.message
      : op?.state === "failed"
        ? op.message
        : phase === "mapping"
          ? `扫描 ${snap.scans || 0} 帧 · 地图更新 ${snap.map_updates || 0} · ${(snap.elapsed_s || 0).toFixed(0)} 秒`
          : "选择地图后，可添加航点和编排巡航顺序。";
    $("#footerStatus").textContent = state.live
      ? "实时视图仅用于建图 · 未启动导航"
      : "单航点导航已接入 · 先定位，再预览路径";
    if (active && !busy && snap.scan_accumulation) {
      const a = snap.scan_accumulation,
        label =
          { stationary: "站定", moving: "移动", turning: "转向" }[a.mode] ||
          "采集";
      message.textContent += ` · ${label}累积 ${(a.window_s || 0).toFixed(2)} 秒 / ${a.frames || 0} 帧 · 有效回波方向 ${a.observed_bins || 0}`;
      if (!a.ready)
        message.textContent +=
          a.reason === "warming_up"
            ? " · 正在积累首帧"
            : " · 回波不足，本帧暂不建图";
    }
    const resume = snap.resume,
      checking = resume && !resume.confirmed && active;
    $("#relocalizeResume").hidden = !checking || resume.backend !== "AMCL";
    $("#relocalizeResume").disabled =
      busy || !["localizing", "awaiting_confirmation"].includes(phase) || stale;
    $("#confirmResume").hidden = !checking;
    $("#confirmResume").disabled =
      busy ||
      phase !== "awaiting_confirmation" ||
      stale ||
      !resume?.alignment?.ready;
    $("#stopScan").textContent = checking ? "取消本轮续扫" : "■ 停止并保存";
    if (checking && !busy) {
      const a = resume.alignment,
        l = snap.localization;
      message.textContent =
        (a ? `墙线匹配 ${(a.ratio * 100).toFixed(0)}% · ` : "") +
        (a?.ready
          ? "定位已通过，请核对橙色雷达与旧墙线后确认续扫"
          : l?.message || "正在载入旧地图与雷达数据，请保持站定");
      if (l?.std_xy_m !== undefined)
        message.textContent += ` · 位置不确定性 ${(l.std_xy_m * 100).toFixed(1)} cm / 朝向 ${l.std_yaw_deg.toFixed(1)}°`;
      if (!a?.ready) message.textContent += " · 位置不对可点击“重新选择位置”";
    }
    if (stale) message.textContent = "仅保留最后的建图记录，当前采集和定位状态待核实。";
    if (b.mapping_status_evidence?.freshness === "invalidated") {
      badge.textContent = "旧建图任务已失效";
      message.textContent = b.mapping_status_evidence.reason;
    }
    if (state.live && checking)
      $("#mapTag").textContent = "旧地图 + 橙色实时雷达 · 尚未追加建图";
    if (state.live && snap.map_updates !== lastMapUpdate) {
      lastMapUpdate = snap.map_updates;
      try {
        let first = !state.grid;
        setGrid(await api("/api/live/grid"));
        if (first) fit();
      } catch (e) {
        /* warm-up without a map */
      }
    }
    if (state.live && stale)
      $("#mapTag").textContent = "数据已停止更新 · 保留最后画面";
    else if (state.live && !checking)
      $("#mapTag").textContent =
        phase === "saved"
          ? "本轮已保存"
          : "实时建图 · " + (snap.scans || 0) + " 帧";
    if (op?.state === "succeeded" && op.id !== state.opSeen) {
      state.opSeen = op.id;
      if (["start_scan", "resume_scan"].includes(op.kind) && !state.dirty)
        await showLive();
      if (op.kind === "stop_save_scan") {
        await loadLibrary();
        if (
          op.result.map_id &&
          !state.dirty &&
          !(typeof mapEdit !== "undefined" && mapEdit)
        )
          await chooseMap(op.result.map_id);
        toast(op.result.message);
      }
    }
    if (typeof navUpdate === "function") navUpdate();
    else studioRefresh();
    draw();
  } catch (e) {
    // Fast failures do not hit the pollBusy path; age their retained evidence too.
    consoleReachable = false;
    refreshConnectionDisplay();
    if (typeof navUpdate === "function") navUpdate();
    draw();
    $("#sessionState").textContent = "控制台连接中断";
    $("#sessionMessage").textContent = e.message;
    $("#newScan").disabled = true;
    $("#stopScan").disabled = true;
    $("#confirmResume").disabled = true;
    $("#relocalizeResume").disabled = true;
    $("#mappingStatus").hidden = false;
  } finally {
    pollBusy = false;
  }
}
async function start() {
  resize();
  new ResizeObserver(() => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => {
      resize();
      if (state.grid && state.scale === 1) fit();
    }, 50);
  }).observe($("#canvasWrap"));
  try {
    await loadLibrary();
    let caps = await api("/api/capabilities"),
      labels = {
        map_editing: "人工编辑地图",
        mapping: "实时扫图",
        mapping_resume: "继续已有地图",
        map_library: "地图档案",
        waypoint_editing: "航点编辑",
        route_editing: "巡航顺序",
        localization: "地图定位",
        path_planning: "路径规划",
        navigation: "航点导航",
        motion_control: "运动控制",
        patrol: "多点巡航",
      };
    for (let [k, label] of Object.entries(labels)) {
      let row = el("div", "capability");
      row.append(
        el("span", "", label),
        el(
          "small",
          caps[k] === "available" ? "available" : "",
          caps[k] === "available" ? "已接入" : "待接入",
        ),
      );
      $("#capabilityList").append(row);
    }
    $("#apiDoc").href = "/api/schema?token=" + encodeURIComponent(token);
    await poll();
    setInterval(poll, 200);
    setInterval(pollNavigationDisplay, 100);
  } catch (e) {
    toast(e.message, true);
    $("#empty").textContent = "读取地图失败：" + e.message;
  }
}
