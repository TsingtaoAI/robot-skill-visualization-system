"use strict";
// SEC camera: window visibility and live video are independent preferences.
(() => {
  const box = document.getElementById("cameraPreview");
  if (!box) return;
  const view = document.getElementById("cameraCanvas"),
    ctx = view.getContext("2d"),
    placeholder = document.getElementById("cameraPlaceholder"),
    status = document.getElementById("cameraStatus"),
    fps = document.getElementById("cameraFps"),
    toggle = document.getElementById("cameraToggle"),
    expand = document.getElementById("cameraExpand"),
    live = document.getElementById("cameraLiveToggle");
  const endpoint = new URL(location.href);
  endpoint.port = "8903";
  endpoint.pathname = "/frame";
  endpoint.search = "";
  endpoint.searchParams.set("token", token);
  function preference(key, fallback) {
    try {
      const v = localStorage.getItem(key);
      return v === null ? fallback : v === "true";
    } catch {
      return fallback;
    }
  }
  let expanded = preference("sec.camera.windowOpen", true),
    streamEnabled = preference("sec.camera.liveEnabled", true),
    sequence = -1,
    controller = null,
    timer = null,
    lastPaint = 0,
    lastFrameAge = 0,
    rateStart = performance.now(),
    count = 0,
    running = false,
    generation = 0,
    followerVisible = !!document.getElementById('followDialog')?.open;
  const active = () => expanded && streamEnabled && !document.hidden && !followerVisible;
  const fresh = () => lastPaint > 0 && lastFrameAge + performance.now() - lastPaint < 1500;
  function save() {
    try {
      localStorage.setItem("sec.camera.windowOpen", String(expanded));
      localStorage.setItem("sec.camera.liveEnabled", String(streamEnabled));
    } catch {}
  }
  function stale(message) {
    box.classList.remove("connected");
    placeholder.hidden = false;
    placeholder.textContent = message;
    status.textContent = message;
    fps.textContent = "— FPS";
  }
  function schedule(ms) {
    clearTimeout(timer);
    if (active()) timer = setTimeout(frame, ms);
  }
  async function frame() {
    if (!active() || running) return;
    running = true;
    const began = performance.now(),
      request = new AbortController(),
      ticket = generation;
    controller = request;
    const valid = () =>
      active() && ticket === generation && !request.signal.aborted;
    const timeout = setTimeout(() => request.abort(), 2600);
    let delay = 50;
    try {
      const url = new URL(endpoint);
      url.searchParams.set("after", String(sequence));
      const res = await fetch(url, {
        signal: request.signal,
        cache: "no-store",
        referrerPolicy: "no-referrer",
      });
      if (!valid()) return;
      if (res.status === 204) {
        if (!fresh()) stale("等待相机画面 · 自动重连");
        delay = 300;
        return;
      }
      if (!res.ok)
        throw Error(
          res.status === 401 ? "相机访问链接已失效" : "相机连接中断 · 自动重连",
        );
      const seq = Number(res.headers.get("X-SEC-Frame-Id"));
      const blob = await res.blob();
      const bitmap = await createImageBitmap(blob);
      try {
        if (!valid() || seq === sequence) return;
        const ageHeader=res.headers.get('X-SEC-Frame-Age-Ms');
        const sourceAge=ageHeader===null?NaN:Number(ageHeader);
        const elapsed=performance.now()-began;
        const waitHeader=res.headers.get('X-SEC-Frame-Wait-Ms');
        const wait=waitHeader===null?0:Number(waitHeader);
        if(!Number.isFinite(wait)||wait<0||wait>elapsed+10)
          throw Error('相机时间信息异常 · 自动重连');
        const displayAge=sourceAge+Math.max(0,elapsed-wait);
        if(!Number.isFinite(sourceAge)||sourceAge<0||displayAge>=1500){
          sequence=seq;stale('视频传输过慢 · 已跳过旧画面');return;
        }
        if (view.width !== bitmap.width || view.height !== bitmap.height) {
          view.width = bitmap.width;
          view.height = bitmap.height;
        }
        ctx.drawImage(bitmap, 0, 0);
        sequence = seq;
        lastPaint = performance.now();
        lastFrameAge = displayAge;
        count++;
        placeholder.hidden = true;
        box.classList.add("connected");
        status.textContent = "实时 · " + view.width + " × " + view.height + ' · 传输年龄≤' + (displayAge/1000).toFixed(1) + '秒';
        if (lastPaint - rateStart >= 1000) {
          fps.textContent =
            ((count * 1000) / (lastPaint - rateStart)).toFixed(0) + " FPS";
          count = 0;
          rateStart = lastPaint;
        }
      } finally {
        bitmap.close();
      }
      delay = Math.max(0, 50 - (performance.now() - began));
    } catch (err) {
      if (active() && ticket === generation) {
        stale(
          err.name === "AbortError"
            ? "视频超时 · 自动重连"
            : err.message === "Failed to fetch"
              ? "相机服务未连接 · 自动重连"
              : err.message,
        );
        delay = 500;
      }
    } finally {
      clearTimeout(timeout);
      controller = null;
      running = false;
      schedule(ticket === generation ? delay : 0);
    }
  }
  function pause() {
    generation++;
    clearTimeout(timer);
    controller?.abort();
    box.classList.remove("connected");
    ctx.clearRect(0, 0, view.width, view.height);
    lastPaint = 0;
    lastFrameAge = 0;
    sequence = -1;
  }
  function refresh() {
    box.classList.toggle("collapsed", !expanded);
    toggle.textContent = expanded ? "收起" : "展开";
    toggle.title = expanded ? "收起窗口，暂停视频" : "展开窗口";
    toggle.setAttribute("aria-expanded", String(expanded));
    expand.disabled = !expanded;
    live.setAttribute("aria-checked", String(streamEnabled));
    live.textContent = streamEnabled ? "实景 开" : "实景 关";
    live.title = streamEnabled ? "关闭实景，保留窗口" : "开启实时摄像头画面";
    pause();
    rateStart = performance.now();
    count = 0;
    if (!streamEnabled) stale("实景已关闭");
    else if (!expanded) stale("窗口已收起 · 视频已暂停");
    else if (document.hidden) stale("页面在后台 · 视频已暂停");
    else if (followerVisible) stale("正在查看跟随相机 · 前视预览已暂停");
    else {
      stale("正在连接 Go2 相机…");
      schedule(0);
    }
  }
  toggle.onclick = () => {
    expanded = !expanded;
    save();
    refresh();
  };
  live.onclick = () => {
    streamEnabled = !streamEnabled;
    save();
    refresh();
  };
  expand.onclick = () => {
    const large = box.classList.toggle("expanded");
    expand.title = large ? "缩小画面" : "放大画面";
    expand.setAttribute("aria-label", expand.title);
  };
  document.addEventListener("visibilitychange", refresh);
  window.addEventListener('sec-follow-visibility', event => {
    followerVisible=!!event.detail;refresh();
  });
  window.addEventListener("pagehide", pause);
  window.addEventListener("pageshow", refresh);
  setInterval(() => {
    if (active() && lastPaint && !fresh())
      stale("画面已中断 · 自动重连");
  }, 500);
  refresh();
})();
