"use strict";
function selectPoint(id) {
  state.selected = id;
  setTab("waypoints");
  renderPoints();
  if (state.mode === "add") $("#pointDetails").open = true;
  draw();
}
function renderPoints() {
  let list = $("#waypointList");
  list.replaceChildren();
  $("#waypointCount").textContent = state.doc.waypoints.length + " 个";
  state.doc.waypoints.forEach((p, i) => {
    let b = el("button", "wp-row" + (p.id === state.selected ? " active" : ""));
    b.type = "button";
    let title = el("div");
    title.append(
      el("strong", "", p.name),
      el(
        "small",
        "",
        `${p.x.toFixed(2)}, ${p.y.toFixed(2)} m · ${((p.yaw * 180) / Math.PI).toFixed(0)}°`,
      ),
    );
    b.append(el("span", "wp-number", i + 1), title);
    b.onclick = () => selectPoint(p.id);
    list.append(b);
  });
  if (!state.doc.waypoints.length)
    list.append(el("div", "empty-list", "还没有航点，在地图上添加第一个。"));
  let p = state.doc.waypoints.find((p) => p.id === state.selected);
  $("#pointEditor").hidden = !p || state.live;
  if (p) {
    $("#pointName").value = p.name;
    $("#pointX").value = p.x.toFixed(3);
    $("#pointY").value = p.y.toFixed(3);
    $("#pointYaw").value = ((p.yaw * 180) / Math.PI).toFixed(1);
  }
  renderRoute();
  updateButtons();
  studioRefresh();
  draw();
}
$("#pointEditor").onsubmit = (e) => {
  e.preventDefault();
  if (state.live) return;
  let p = state.doc.waypoints.find((x) => x.id === state.selected);
  if (!p) return;
  let next = {
    ...p,
    name: $("#pointName").value.trim(),
    x: +$("#pointX").value,
    y: +$("#pointY").value,
    yaw: (+$("#pointYaw").value * Math.PI) / 180,
  };
  if (!free(next)) {
    toast("航点必须位于白色已观测空地区域", true);
    return;
  }
  Object.assign(p, next);
  dirty();
  renderPoints();
};
$("#removePoint").onclick = () => {
  if (state.live) return;
  state.doc.waypoints = state.doc.waypoints.filter(
    (p) => p.id !== state.selected,
  );
  state.doc.route.waypoint_ids = state.doc.route.waypoint_ids.filter(
    (id) => id !== state.selected,
  );
  state.selected = null;
  dirty();
  renderPoints();
};
let routeDrag = null;
function clearRouteDrag() {
  routeDrag = null;
  for (const row of document.querySelectorAll('#routeList .route-row'))
    row.classList.remove('dragging', 'drop-before', 'drop-after');
}
function moveRoutePoint(id, target, after) {
  if (!state.id || state.live || id === target) return;
  const order = state.doc.route.waypoint_ids;
  if (!order.includes(id) || !order.includes(target)) return;
  const next = order.filter(x => x !== id);
  next.splice(next.indexOf(target) + (after ? 1 : 0), 0, id);
  if (next.every((x, i) => x === order[i])) return;
  state.doc.route.waypoint_ids = next;
  dirty();
  renderRoute();
  draw();
  const handle = [...document.querySelectorAll('#routeList .route-handle')].find(b => b.dataset.id === id);
  handle?.focus({preventScroll: true});
  toast(`已移到第 ${next.indexOf(id) + 1} 位，请保存巡航顺序`);
}
function renderRoute() {
  clearRouteDrag();
  let list = $("#routeList"),
    order = state.doc.route.waypoint_ids;
  list.replaceChildren();
  let all = [
    ...order
      .map((id) => state.doc.waypoints.find((p) => p.id === id))
      .filter(Boolean),
    ...state.doc.waypoints.filter((p) => !order.includes(p.id)),
  ];
  for (let p of all) {
    let row = el("div", "route-row"),
      check = el("input");
    check.type = "checkbox";
    check.checked = order.includes(p.id);
    check.disabled = state.live;
    check.onchange = () => {
      if (check.checked) order.push(p.id);
      else state.doc.route.waypoint_ids = order.filter((x) => x !== p.id);
      dirty();
      renderRoute();
      draw();
    };
    check.setAttribute('aria-label', `将 ${p.name} 加入巡航`);
    const i = order.indexOf(p.id), handle = el('button', 'route-handle', '⠿');
    handle.type = 'button';handle.dataset.id = p.id;
    handle.disabled = state.live || i < 0;
    handle.draggable = !handle.disabled;
    handle.title = '拖动调整顺序；也可聚焦后按上下方向键';
    handle.setAttribute('aria-label', `调整 ${p.name} 的巡航顺序`);
    handle.onkeydown = e => {
      if (!['ArrowUp', 'ArrowDown'].includes(e.key)) return;
      e.preventDefault();
      const delta = e.key === 'ArrowUp' ? -1 : 1;
      moveRoutePoint(p.id, order[i + delta], delta > 0);
    };
    handle.ondragstart = e => {
      if (state.live || !state.id || i < 0) {e.preventDefault();return;}
      routeDrag = {id:p.id, map:state.id, doc:state.doc};
      e.dataTransfer.effectAllowed = 'move';
      e.dataTransfer.setData('text/plain', p.id);
      row.classList.add('dragging');
    };
    handle.ondragend = clearRouteDrag;
    const acceptsDrop = () => routeDrag && !state.live && routeDrag.map === state.id &&
      routeDrag.doc === state.doc && i >= 0 && routeDrag.id !== p.id;
    const dropAfter = e => e.clientY >= row.getBoundingClientRect().top + row.getBoundingClientRect().height / 2;
    row.ondragover = e => {
      if (!acceptsDrop()) return;
      e.preventDefault();e.dataTransfer.dropEffect = 'move';
      for (const other of list.children) other.classList.remove('drop-before', 'drop-after');
      row.classList.add(dropAfter(e) ? 'drop-after' : 'drop-before');
    };
    row.ondragleave = e => {
      if (!row.contains(e.relatedTarget)) row.classList.remove('drop-before', 'drop-after');
    };
    row.ondrop = e => {
      if (!acceptsDrop()) return;
      e.preventDefault();
      const id = routeDrag.id, after = dropAfter(e);
      clearRouteDrag();moveRoutePoint(id, p.id, after);
    };
    row.append(handle, check, el('span', 'route-position', i < 0 ? '—' : i + 1), el('span', 'route-name', p.name));
    list.append(row);
  }
  if (!all.length)
    list.append(el("div", "empty-list", "先添加航点，再安排访问顺序。"));
  $("#routeLoop").checked = state.doc.route.loop;
}
$("#routeLoop").onchange = (e) => {
  if (state.live) return;
  state.doc.route.loop = e.target.checked;
  dirty();
  draw();
};
async function savePoints() {
  if (!state.id || state.live) return;
  try {
    state.doc = await api(
      "/api/maps/" + state.id + "/waypoints",
      "PUT",
      state.doc,
    );
    state.dirty = false;
    $("#dirty").hidden = true;
    await loadLibrary();
    renderPoints();
    toast("航点与巡航顺序已保存");
  } catch (e) {
    toast(e.message, true);
  }
}
$("#savePoints").onclick = savePoints;
$("#saveRoute").onclick = savePoints;
