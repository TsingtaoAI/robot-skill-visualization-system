"use strict";
function library() {
  let list = $("#mapList");
  list.replaceChildren();
  $("#mapCount").textContent = state.maps.length;
  for (let m of state.maps.filter((m) =>
    m.name
      .toLocaleLowerCase()
      .includes(($("#mapSearch").value || "").trim().toLocaleLowerCase()),
  )) {
    let b = el(
      "button",
      "map-card" + (m.id === state.id && !state.live ? " active" : ""),
    );
    b.append(
      el("strong", "", m.name),
      el(
        "small",
        "",
        `${timeLabel(m.created_at)} · ${m.waypoint_count} 个航点`,
      ),
    );
    b.append(
      el(
        "span",
        "map-kind",
        m.source_kind === "manual_edit"
          ? "人工编辑版"
          : m.parent_map_id
            ? "续扫地图"
            : "原始扫描",
      ),
    );
    b.setAttribute("aria-pressed", String(m.id === state.id && !state.live));
    b.onclick = () => chooseMap(m.id);
    list.append(b);
  }
  if (!list.children.length)
    list.append(
      el(
        "div",
        "help",
        state.maps.length ? "没有匹配的地图" : "暂无地图，点击“新建扫图”创建。",
      ),
    );
}
async function loadLibrary() {
  let b = await api("/api/maps");
  state.maps = b.maps;
  library();
  if (!state.id && state.maps.length && !state.live)
    await chooseMap(state.maps[0].id);
}
function allowSwitch() {
  if (typeof mapEdit !== "undefined" && mapEdit && !cancelMapEdit())
    return false;
  return (
    !state.dirty || confirm("当前航点修改尚未保存。放弃这些修改并切换吗？")
  );
}
async function chooseMap(id) {
  if (!allowSwitch()) return;
  state.mapLoading = true;
  if (typeof mapEditRefresh === "function") mapEditRefresh();
  try {
    let [grid, doc] = await Promise.all([
      api("/api/maps/" + id + "/grid"),
      api("/api/maps/" + id + "/waypoints"),
    ]);
    state.id = id;
    state.live = false;
    state.doc = doc;
    state.selected = null;
    state.dirty = false;
    $("#dirty").hidden = true;
    setGrid(grid);
    setMode("inspect");
    let m = state.maps.find((x) => x.id === id);
    $("#mapTitle").textContent = m?.name || "已保存地图";
    $("#mapMeta").textContent =
      `${timeLabel(m.created_at)} · ${(grid.resolution * 100).toFixed(0)} cm / 格 · 栅格范围 ${(grid.w * grid.resolution).toFixed(1)} × ${(grid.h * grid.resolution).toFixed(1)} m`;
    $("#mapTag").textContent = "已保存地图 · map 坐标";
    library();
    renderPoints();
    updateButtons();
    fit();
  } catch (e) {
    toast(e.message, true);
  } finally {
    state.mapLoading = false;
    if (typeof mapEditRefresh === "function") mapEditRefresh();
  }
}
