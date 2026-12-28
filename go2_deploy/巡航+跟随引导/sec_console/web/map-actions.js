"use strict";
$("#download").onclick = () => {
  if (state.id)
    location.href =
      "/api/maps/" +
      encodeURIComponent(state.id) +
      "/download?token=" +
      encodeURIComponent(token);
};
$("#deleteMap").onclick = async () => {
  if (!state.id || state.live || state.deleting) return;
  const id = state.id,
    revision = state.doc.revision,
    name = state.maps.find((m) => m.id === id)?.name || id;
  if (
    !confirm(
      `删除地图“${name}”？\n\n这张地图及其航点、巡航顺序将移入控制台回收目录；原始采集备份保留。${state.dirty ? "\n当前未保存的航点修改也将放弃。" : ""}`,
    )
  )
    return;
  state.deleting = true;
  updateButtons();
  try {
    await api("/api/maps/" + encodeURIComponent(id), "DELETE", { revision });
    if (state.id === id && !state.live) {
      state.id = null;
      state.grid = null;
      state.image = null;
      state.selected = null;
      state.dirty = false;
      state.doc = {
        revision: 0,
        waypoints: [],
        route: { waypoint_ids: [], loop: false },
      };
      $("#dirty").hidden = true;
      $("#mapTitle").textContent = "地图与航点";
      $("#mapMeta").textContent = "选择已有地图，或开始新一轮扫图";
      $("#mapTag").textContent = "暂无地图";
      $("#empty").hidden = false;
      $("#empty").textContent = "暂无地图，点击“开始扫图”创建。";
      setMode("inspect");
      renderPoints();
      draw();
    }
    await loadLibrary();
    toast("地图已移入回收目录，原始采集备份保留");
  } catch (e) {
    toast(e.message, true);
  } finally {
    state.deleting = false;
    updateButtons();
  }
};
$("#newScan").onclick = () => {
  $("#scanName").value = "新场景 · " + timeLabel(Date.now() / 1000);
  $("#scanDialog").showModal();
};
async function openResume() {
  const retry =
    state.live &&
    state.robot?.snapshot?.resume &&
    !state.robot.snapshot.resume.confirmed &&
    ["localizing", "awaiting_confirmation"].includes(
      state.robot.current?.phase,
    );
  if ((!state.id && !retry) || (state.live && !retry) || state.deleting) return;
  const id = retry ? state.robot.current.parent_map_id : state.id,
    dialog = $("#resumeDialog");
  dialog.dataset.mapId = id;
  dialog.dataset.sessionId = retry ? state.robot.current.id : "";
  dialog.dataset.generation = retry
    ? state.robot.snapshot.resume.generation
    : "";
  $("#resumeTitle").textContent = retry ? "重新选择续扫位置" : "继续这张地图";
  $("#resumeName").disabled = !!retry;
  $("#startResume").textContent = retry ? "重新自动定位" : "粗略定位并自动修正";
  const name = state.maps.find((m) => m.id === id)?.name || id;
  if (state.resumeDraft?.map_id !== id)
    state.resumeDraft = { map_id: id, name: (name + " · 续扫").slice(0, 80) };
  const d = state.resumeDraft;
  $("#resumeMapName").textContent = name;
  $("#resumeName").value = d.name;
  $("#resumeX").value = d.x ?? "";
  $("#resumeY").value = d.y ?? "";
  $("#resumeYaw").value =
    d.yaw === undefined ? "" : ((d.yaw * 180) / Math.PI).toFixed(1);
  $("#resumeArchive").textContent = "正在检查轨迹图档案…";
  $("#resumeMessage").textContent = "";
  $("#startResume").disabled = true;
  dialog.showModal();
  try {
    const info = await api(
      "/api/maps/" + encodeURIComponent(id) + "/resume-info",
    );
    if (!dialog.open || dialog.dataset.mapId !== id) return;
    $("#resumeArchive").textContent = info.archive_present
      ? "轨迹图档案齐全"
      : "缺少完整的 SLAM 轨迹图";
    $("#resumeMessage").textContent = info.message;
    $("#startResume").disabled = !info.available;
  } catch (e) {
    $("#resumeArchive").textContent = "检查未完成";
    $("#resumeMessage").textContent = e.message;
  }
}
$("#resumeMap").onclick = openResume;
$("#relocalizeResume").onclick = async () => {
  try {
    if (!state.live) await showLive();
    await openResume();
  } catch (e) {
    toast(e.message, true);
  }
};
$("#pickResumePose").onclick = () => {
  state.resumeDraft.name = $("#resumeName").value;
  $("#resumeDialog").close();
  setMode("resume_position");
  $("#mapHint").textContent =
    "先点击机器狗当前所在的白色空地，再点击机头指向的方向";
  toast("点击大致位置，然后点击机头朝向；系统会自动修正");
};
$("#resumeForm").onsubmit = async (e) => {
  if (e.submitter?.id !== "startResume") return;
  e.preventDefault();
  const id = $("#resumeDialog").dataset.mapId;
  $("#startResume").disabled = true;
  const dialog = $("#resumeDialog"),
    retry = !!dialog.dataset.sessionId;
  try {
    await api(
      retry ? "/api/scan/resume/relocalize" : "/api/scan/resume",
      "POST",
      {
        map_id: id,
        name: $("#resumeName").value,
        session_id: dialog.dataset.sessionId,
        generation: dialog.dataset.generation,
        initial_pose: {
          frame: "map",
          x: +$("#resumeX").value,
          y: +$("#resumeY").value,
          yaw: (+$("#resumeYaw").value * Math.PI) / 180,
        },
      },
    );
    dialog.close();
    setMode("inspect");
    toast("AMCL 正在根据实时雷达修正粗略位置，请让机器狗站定");
    await poll();
  } catch (err) {
    toast(err.message, true);
    $("#startResume").disabled = false;
  }
};
$("#confirmResume").onclick = async () => {
  if (!state.robot?.current) return;
  if (
    !confirm(
      "请确认橙色实时雷达点与旧地图墙线重合，机器狗仍保持站定。确认后开始续扫，由你遥控移动。",
    )
  )
    return;
  try {
    await api("/api/scan/resume/confirm", "POST", {
      session_id: state.robot.current.id,
      generation: state.robot.snapshot?.resume?.generation,
    });
    toast("正在切换到续扫，请暂时保持站定");
    await poll();
  } catch (e) {
    toast(e.message, true);
  }
};
$("#scanDialog").addEventListener("close", async () => {
  if ($("#scanDialog").returnValue !== "start") return;
  try {
    await api("/api/scan/start", "POST", { name: $("#scanName").value });
    toast("开始扫图请求已提交，正在连接数据");
    await poll();
  } catch (e) {
    toast(e.message, true);
  }
});
$("#stopScan").onclick = async () => {
  try {
    await api("/api/scan/stop-save", "POST", {});
    toast("正在停止采集并保存地图");
    await poll();
  } catch (e) {
    toast(e.message, true);
  }
};
async function showLive() {
  if (!allowSwitch()) return;
  state.live = true;
  state.dirty = false;
  state.selected = null;
  $("#dirty").hidden = true;
  setMode("inspect");
  updateButtons();
  renderPoints();
  library();
  $("#mapTitle").textContent = state.robot?.current?.name || "实时建图";
  $("#mapMeta").textContent = "只启动采集与建图 · 由你遥控机器狗移动";
  $("#mapTag").textContent = "实时建图 · 未保存";
  try {
    setGrid(await api("/api/live/grid"));
    fit();
  } catch (e) {
    state.grid = null;
    state.image = null;
    $("#empty").hidden = false;
    $("#empty").textContent = "正在等待第一张实时地图…";
    draw();
  }
}
$("#liveView").onclick = showLive;
