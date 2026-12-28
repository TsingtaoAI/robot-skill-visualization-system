"use strict";
function toast(message, error = false) {
  clearTimeout(toastTimer);
  let e = $("#toast");
  e.textContent = message;
  e.className = error ? "error" : "";
  e.hidden = false;
  toastTimer = setTimeout(() => (e.hidden = true), 6000);
}
function timeLabel(value) {
  return new Intl.DateTimeFormat("zh-CN", {
    timeZone: "Asia/Shanghai",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(new Date(value * 1000));
}
function el(tag, cls, text) {
  let e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}
function dirty() {
  state.dirty = true;
  $("#dirty").hidden = false;
  updateButtons();
}
function updateButtons() {
  let edit = !!state.id && !state.live;
  $("#savePoints").disabled = !edit || !state.dirty;
  $("#saveRoute").disabled = !edit || !state.dirty;
  $("#addMode").disabled = !edit;
  $("#download").disabled = !state.id;
  $("#deleteMap").disabled = !edit || !!state.deleting;
  $("#resumeMap").disabled = !edit || !!state.deleting;
  $("#pointEditor").hidden = !edit || !state.selected;
  $("#routeLoop").disabled = !edit;
  $("#waypointPanel").style.opacity = state.live ? ".55" : "1";
  $("#routePanel").style.opacity = state.live ? ".55" : "1";
  if (typeof navUpdate === "function") navUpdate();
  if (typeof mapEditRefresh === "function") mapEditRefresh();
}
function setTab(tab) {
  state.tab = tab;
  for (let e of document.querySelectorAll("[data-tab]")) {
    e.classList.toggle("active", e.dataset.tab === tab);
    e.setAttribute("aria-selected", String(e.dataset.tab === tab));
  }
  for (let [t, id] of [
    ["waypoints", "waypointPanel"],
    ["route", "routePanel"],
    ["interfaces", "interfacesPanel"],
  ])
    $("#" + id).hidden = t !== tab;
  studioRefresh();
  draw();
}
for (let e of document.querySelectorAll("[data-tab]"))
  e.onclick = () => setTab(e.dataset.tab);
