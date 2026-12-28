"use strict";
function setMode(mode) {
  state.mode = mode;
  $("#inspectMode").classList.toggle("selected", mode === "inspect");
  $("#addMode").classList.toggle("selected", mode === "add");
  canvas.classList.toggle(
    "adding",
    mode === "add" || mode === "erase_select" || mode === "free_select",
  );
  $("#mapHint").textContent =
    mode === "add"
      ? "点击白色空地区域添加航点；选中后拖动方向手柄设置朝向"
      : "在航点区开启“地图调整朝向” · 滚轮缩放 · 拖动空白平移";
  if (typeof mapEditRefresh === "function") mapEditRefresh();
}
$("#inspectMode").onclick = () => setMode("inspect");
$("#addMode").onclick = () => {
  if (!state.live && state.id) setMode("add");
};
$("#fit").onclick = fit;
function zoom(factor, x = canvas.clientWidth / 2, y = canvas.clientHeight / 2) {
  let old = state.scale;
  state.scale = Math.max(0.1, Math.min(12, old * factor));
  state.ox = x - ((x - state.ox) * state.scale) / old;
  state.oy = y - ((y - state.oy) * state.scale) / old;
  draw();
}
$("#zoomIn").onclick = () => zoom(1.3);
$("#zoomOut").onclick = () => zoom(1 / 1.3);
canvas.onwheel = (e) => {
  e.preventDefault();
  let r = canvas.getBoundingClientRect();
  zoom(e.deltaY < 0 ? 1.12 : 1 / 1.12, e.clientX - r.left, e.clientY - r.top);
};
let gesture = null;
canvas.onpointerdown = (e) => {
  if (typeof mapEditPointer === "function" && mapEditPointer("down", e)) return;
  canvas.setPointerCapture(e.pointerId);
  gesture = {
    x: e.clientX,
    y: e.clientY,
    ox: state.ox,
    oy: state.oy,
    moved: false,
  };
};
canvas.onpointermove = (e) => {
  if (typeof mapEditPointer === "function" && mapEditPointer("move", e)) return;
  if (!state.grid) return;
  let r = canvas.getBoundingClientRect(),
    p = world(e.clientX - r.left, e.clientY - r.top);
  $("#cursor").textContent = `X ${p.x.toFixed(2)} · Y ${p.y.toFixed(2)} m`;
  if (gesture) {
    let dx = e.clientX - gesture.x,
      dy = e.clientY - gesture.y;
    if (Math.hypot(dx, dy) > 4) gesture.moved = true;
    if (gesture.moved) {
      state.ox = gesture.ox + dx;
      state.oy = gesture.oy + dy;
      draw();
    }
  }
};
canvas.onpointerup = (e) => {
  if (typeof mapEditPointer === "function" && mapEditPointer("up", e)) return;
  if (!gesture) return;
  let moved = gesture.moved;
  gesture = null;
  if (typeof mapEdit !== "undefined" && mapEdit) return;
  if (
    moved ||
    !state.grid ||
    (state.live && !["resume_position", "resume_heading"].includes(state.mode))
  )
    return;
  let r = canvas.getBoundingClientRect(),
    sx = e.clientX - r.left,
    sy = e.clientY - r.top;
  if (state.mode === "resume_position") {
    let p = world(sx, sy);
    if (!free(p)) {
      toast("请选择白色已观测空地", true);
      return;
    }
    Object.assign(state.resumeDraft, p);
    setMode("resume_heading");
    $("#mapHint").textContent =
      "再点击机头朝向的方向（距离当前位置至少 20 厘米）";
    draw();
    return;
  }
  if (state.mode === "resume_heading") {
    let p = world(sx, sy),
      d = state.resumeDraft;
    if (Math.hypot(p.x - d.x, p.y - d.y) < 0.2) {
      toast("请点击稍远一些的位置来指定朝向");
      return;
    }
    d.yaw = Math.atan2(p.y - d.y, p.x - d.x);
    setMode("inspect");
    openResume();
    return;
  }
  if (typeof navPick === "function" && navPick(world(sx, sy))) return;
  let hit = state.doc.waypoints.find((p) => {
    let [x, y] = screen(p);
    return Math.hypot(x - sx, y - sy) < 16;
  });
  if (hit) {
    selectPoint(hit.id);
    return;
  }
  if (state.mode === "add") {
    let p = world(sx, sy);
    if (!free(p)) {
      toast("请选择白色已观测空地区域", true);
      return;
    }
    let id =
      "wp_" +
      (crypto.randomUUID
        ? crypto.randomUUID()
        : Date.now().toString(16)
      ).replaceAll("-", "");
    state.doc.waypoints.push({
      id,
      name: "航点 " + (state.doc.waypoints.length + 1),
      x: p.x,
      y: p.y,
      yaw: 0,
    });
    state.doc.route.waypoint_ids.push(id);
    dirty();
    renderPoints();
    selectPoint(id);
  }
};
canvas.onpointercancel = (e) => {
  if (typeof mapEditPointer === "function") mapEditPointer("cancel", e);
  gesture = null;
};
