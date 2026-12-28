"use strict";
/* Waypoint heading editor: UI only. Uses the existing waypoint save/revision API. */
var waypointHeading = (() => {
  const handle = document.getElementById("headingHandle");
  const bar = document.getElementById("headingBar");
  const label = document.getElementById("headingLabel");
  const save = document.getElementById("saveHeading");
  const toggle = document.getElementById("headingEditToggle");
  const control = document.getElementById("headingEditControl");
  let drag = null,
    saving = false,
    selectionKey = null;
  function point() {
    return state.doc.waypoints.find((p) => p.id === state.selected);
  }
  function editable() {
    const n = state.robot?.navigation || {};
    return (
      toggle.checked &&
      !!state.grid &&
      !!state.id &&
      !state.live &&
      !state.mapLoading &&
      !saving &&
      ["inspect", "add"].includes(state.mode) &&
      !(typeof mapEdit !== "undefined" && mapEdit) &&
      !n.motion_enabled &&
      !n.starting_request &&
      !["verifying", "configuring"].includes(n.state) &&
      !(typeof navBusy !== "undefined" && navBusy)
    );
  }
  function degrees(yaw) {
    return Math.round((yaw * 1800) / Math.PI) / 10;
  }
  function normalize(yaw) {
    return Math.atan2(Math.sin(yaw), Math.cos(yaw));
  }
  function angleAt(x, y, center) {
    if (Math.hypot(x - center[0], y - center[1]) < 18) return null;
    return Math.atan2(center[1] - y, x - center[0]);
  }
  function restoreDrag() {
    if (!drag) return;
    const old = drag;
    drag = null;
    old.point.yaw = old.yaw;
    state.dirty = old.dirty;
    $("#dirty").hidden = !state.dirty;
    if (handle.hasPointerCapture(old.pointerId))
      handle.releasePointerCapture(old.pointerId);
    renderPoints();
  }
  function render() {
    const p = point(),
      key = p ? state.id + ":" + p.id : null;
    if (selectionKey !== key) {
      selectionKey = key;
      toggle.checked = false;
    }
    control.hidden = !p || state.live;
    const n = state.robot?.navigation || {};
    toggle.disabled =
      saving ||
      !!n.motion_enabled ||
      !!n.starting_request ||
      ["verifying", "configuring"].includes(n.state);
    const allowed = editable();
    if (drag && (!allowed || p !== drag.point)) {
      restoreDrag();
      return;
    }
    const visible =
      toggle.checked &&
      !!p &&
      !state.live &&
      ["inspect", "add"].includes(state.mode) &&
      !(typeof mapEdit !== "undefined" && mapEdit);
    bar.hidden = !visible;
    if (!visible) {
      handle.hidden = true;
      return;
    }
    const [x, y] = screen(p),
      hx = x + 64 * Math.cos(p.yaw),
      hy = y - 64 * Math.sin(p.yaw);
    handle.hidden =
      !allowed ||
      hx < 18 ||
      hy < 18 ||
      hx > canvas.clientWidth - 18 ||
      hy > canvas.clientHeight - 18;
    handle.style.left = hx + "px";
    handle.style.top = hy + "px";
    handle.style.setProperty("--heading-angle", -p.yaw + "rad");
    handle.setAttribute("aria-valuenow", String(degrees(p.yaw)));
    handle.setAttribute("aria-valuetext", degrees(p.yaw) + " 度");
    label.textContent = p.name + " · " + degrees(p.yaw) + "°";
    $("#headingHelp").textContent =
      !allowed && !saving
        ? "任务执行期间不可编辑朝向"
        : saving
          ? "正在保存…"
          : drag
            ? "拖动设置方向 · Esc 取消"
            : state.dirty
              ? "朝向已调整，点击保存生效"
              : "拖动圆形方向手柄 · 方向键可微调";
    save.disabled = !allowed || !state.dirty || !!drag;
    handle.classList.toggle("dragging", !!drag);
  }
  function update(e) {
    if (!drag || drag.pointerId !== e.pointerId) return;
    if (!editable()) {
      restoreDrag();
      return;
    }
    const r = canvas.getBoundingClientRect(),
      yaw = angleAt(e.clientX - r.left, e.clientY - r.top, screen(drag.point));
    if (yaw === null) return;
    const next = e.shiftKey
      ? normalize((Math.round(yaw / (Math.PI / 12)) * Math.PI) / 12)
      : yaw;
    if (Math.abs(normalize(next - drag.point.yaw)) < 1e-6) return;
    drag.point.yaw = next;
    $("#pointYaw").value = degrees(next);
    dirty();
    draw();
  }
  toggle.addEventListener("change", () => {
    if (!toggle.checked && drag) restoreDrag();
    if (!toggle.checked && state.dirty) $("#pointDetails").open = true;
    draw();
  });
  handle.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || drag || !editable() || !point()) return;
    e.preventDefault();
    e.stopPropagation();
    handle.focus();
    drag = {
      point: point(),
      yaw: point().yaw,
      dirty: state.dirty,
      pointerId: e.pointerId,
    };
    handle.setPointerCapture(e.pointerId);
    render();
  });
  handle.addEventListener("pointermove", (e) => {
    if (drag) {
      e.preventDefault();
      update(e);
    }
  });
  handle.addEventListener("pointerup", (e) => {
    if (!drag || drag.pointerId !== e.pointerId) return;
    e.preventDefault();
    update(e);
    if (!drag) return;
    const id = drag.pointerId;
    drag = null;
    if (handle.hasPointerCapture(id)) handle.releasePointerCapture(id);
    renderPoints();
  });
  handle.addEventListener("pointercancel", restoreDrag);
  handle.addEventListener("lostpointercapture", () => {
    if (drag) restoreDrag();
  });
  handle.addEventListener("keydown", (e) => {
    if (
      !editable() ||
      !point() ||
      drag ||
      !["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"].includes(e.key)
    )
      return;
    e.preventDefault();
    const sign = ["ArrowLeft", "ArrowUp"].includes(e.key) ? 1 : -1;
    point().yaw = normalize(
      point().yaw + (sign * (e.shiftKey ? 15 : 1) * Math.PI) / 180,
    );
    dirty();
    renderPoints();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && drag) {
      e.preventDefault();
      restoreDrag();
    }
  });
  save.addEventListener("click", async () => {
    if (!editable() || !state.dirty || drag) return;
    saving = true;
    render();
    try {
      await savePoints();
      if (!state.dirty) toggle.checked = false;
    } finally {
      saving = false;
      render();
    }
  });
  return { render, angleAt };
})();
