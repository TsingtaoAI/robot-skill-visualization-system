"use strict";
function studioRefresh() {
  const n = state.robot?.navigation || {},
    active = !!n.current?.active,
    matching = active && n.map_id === state.id && !state.live,
    stale = navigationDataAge(n) > 3,
    unknown = !!n.current && stale;
  const scanActive = [
      "starting",
      "mapping",
      "stopping",
      "saving",
      "localizing",
      "awaiting_confirmation",
      "resuming",
    ].includes(state.robot?.current?.phase),
    op = state.robot?.operation;
  $("#mappingStatus").hidden =
    !scanActive &&
    !(
      op?.state === "failed" &&
      [
        "start_scan",
        "resume_scan",
        "confirm_resume",
        "relocalize_resume",
        "stop_save_scan",
      ].includes(op.kind)
    );
  $("#viewCaption").textContent = state.live
    ? "实时建图"
    : { waypoints: "单点导航", route: "巡航任务", interfaces: "运行诊断" }[
        state.tab
      ] || "地图工作台";
  $("#quickBattery").textContent =
    active && !stale && n.body?.soc != null ? n.body.soc + "%" : "—";
  const loc = matching && !stale ? n.localization : null,
    a = matching && !stale ? n.alignment : null;
  $("#quickLocation").replaceChildren(
    document.createTextNode(
      loc?.std_xy_m != null ? (loc.std_xy_m * 100).toFixed(0) : "—",
    ),
    el("small", "", "cm"),
  );
  $("#quickMatch").replaceChildren(
    document.createTextNode(
      a?.ratio != null ? (a.ratio * 100).toFixed(0) : "—",
    ),
    el("small", "", "%"),
  );
  $("#localizationContext").textContent = unknown ? "定位状态待核实，旧任务记录仅供参考" : active
    ? matching
      ? "停车保留定位；结束后可扫图"
      : "定位运行在另一张地图"
    : scanActive
      ? "正在建图，完成后再启动导航定位"
      : "定位完成后可规划路径";
  $("#navBadge").dataset.tone =
    matching && !stale && a?.ready ? "good" : active ? "warn" : "";
  if (!active && !unknown) {
    $("#navBadge").textContent = "未启动定位";
    $("#navMessage").textContent = scanActive
      ? "建图过程中请使用遥控器移动机器狗。"
      : "先启动地图定位，再选择航点或设置巡航顺序。";
  }
  $("#navMessage").title = $("#navMessage").textContent;
  const history = $("#navStopHistory").textContent;
  $("#stopDetails").textContent = history || "暂无停车记录";
  $("#viewStopDetails").hidden = !history;
  document.querySelector(".task-feedback").dataset.tone =
    active &&
    [
      "error",
      "stopped",
      "localization_wait",
      "correction_wait",
      "obstacle_wait",
    ].includes(n.state)
      ? "warn"
      : "";
  const selected = state.doc.waypoints.find((p) => p.id === state.selected);
  $("#startNav").textContent = selected
    ? "前往 " + selected.name + " →"
    : "前往选中航点 →";
  $("#routeCount").textContent = state.doc.route.waypoint_ids.length + " 点";
  const settings = n.speed_settings;
  $("#speedSummary").textContent =
    typeof speedDirty !== "undefined" && speedDirty
      ? "修改未保存"
      : settings
        ? settings.linear_mps.toFixed(2) +
          " m/s · " +
          settings.angular_rps.toFixed(2) +
          " rad/s"
        : "下次任务生效";
  const editing = typeof mapEdit !== "undefined" && !!mapEdit;
  $("#taskDock").hidden = state.tab === "interfaces" || state.live || editing;
  $("#singleTaskActions").hidden = state.tab !== "waypoints";
  $("#patrolTaskActions").hidden = state.tab !== "route";
  document.querySelector(".task-feedback").hidden = !active && !scanActive && !unknown;
  if (!active && !unknown) {
    $("#navBlockReason").textContent = "先启动地图定位，再预览前往路线。";
    $("#patrolStatus").textContent =
      "已选择 " +
      state.doc.route.waypoint_ids.length +
      " 个航点。先启动定位，再预览首段路线。";
  }
  $("#patrolStatus").title = $("#startPatrol").title;
  $("#navBlockReason").title = $("#navBlockReason").textContent;
  $("#mapTitle").title = $("#mapTitle").textContent;
  $("#stopNav").title = "停止当前单点导航或巡航任务，保留定位服务";
  if (!state.live)
    $("#footerStatus").textContent = unknown ? "当前状态未知 · 停止请求不等于已确认停车" : active
      ? "定位已开启 · 执行任务时请保持页面在线"
      : "选择地图后启动定位 · 扫图由遥控器操作";
}
$("#mapSearch").oninput = library;
$("#viewStopDetails").onclick = () => setTab("interfaces");
for (const button of document.querySelectorAll('[role="tab"]'))
  button.onkeydown = (e) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
    e.preventDefault();
    const tabs = [...document.querySelectorAll('[role="tab"]')],
      i = tabs.indexOf(button),
      j =
        e.key === "Home"
          ? 0
          : e.key === "End"
            ? tabs.length - 1
            : (i + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) %
              tabs.length;
    tabs[j].focus();
    tabs[j].click();
  };

window.addEventListener("beforeunload", (e) => {
  if (state.dirty || (typeof mapEditDirty === "function" && mapEditDirty())) {
    e.preventDefault();
    e.returnValue = "";
  }
});
window.addEventListener("DOMContentLoaded", start, { once: true });
