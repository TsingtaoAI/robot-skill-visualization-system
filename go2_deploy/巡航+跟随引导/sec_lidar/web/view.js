/* Passive latest-frame viewer. No robot, navigation, or mapping commands. */
(function (root, factory) {
  'use strict';
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else { root.SecLidar = api; api.createApp(root); }
})(typeof window === 'object' ? window : globalThis, function () {
  'use strict';
  const MAX_META = 4096, MAX_POINTS = 6000, MAX_HISTORY = 30000, STALE_S = 1.5;
  const RAW_TOPIC = '/utlidar/cloud', DESKEWED_TOPIC = '/utlidar/cloud_deskewed';
  const finite = v => typeof v === 'number' && Number.isFinite(v);
  const integer = v => Number.isSafeInteger(v);

  function decodeFrame(buffer) {
    if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 10 || buffer.byteLength > 8 + MAX_META + MAX_POINTS * 12)
      throw Error('点云数据大小无效');
    const view = new DataView(buffer), n = view.getUint32(0, true), bytes = view.getUint32(4, true);
    if (n < 2 || n > MAX_META || bytes > MAX_POINTS * 12 || buffer.byteLength !== 8 + n + bytes)
      throw Error('点云数据长度不匹配');
    const meta = JSON.parse(new TextDecoder('utf-8', {fatal: true}).decode(new Uint8Array(buffer, 8, n)));
    if (!meta || meta.protocol !== 1 || meta.kind !== 'frame' ||
        !((meta.topic === RAW_TOPIC && meta.frame_id === 'utlidar_lidar') ||
          (meta.topic === DESKEWED_TOPIC && meta.frame_id === 'odom')) ||
        !integer(meta.points) || meta.points < 1 || meta.points > MAX_POINTS || bytes !== meta.points * 12 ||
        !integer(meta.source_points) || meta.source_points < meta.points || meta.source_points > 200000 ||
        !integer(meta.seq) || meta.seq < 1 || !integer(meta.display_sequence) || meta.display_sequence < 1 ||
        !finite(meta.stamp) || meta.stamp <= 0 ||
        !finite(meta.source_hz) || meta.source_hz < 0 || meta.source_hz > 1000 ||
        !finite(meta.source_age_s) || meta.source_age_s < 0 ||
        typeof meta.sampled !== 'boolean' ||
        !['boot_id', 'stream_id'].every(k => typeof meta[k] === 'string' && /^[A-Za-z0-9_-]{1,128}$/.test(meta[k])))
      throw Error('点云来源或时间信息无效');
    const points = new Float32Array(meta.points * 3);
    for (let i = 0; i < points.length; i++) {
      const value = view.getFloat32(8 + n + i * 4, true);
      if (!Number.isFinite(value) || Math.abs(value) > 1000000) throw Error('点云坐标无效');
      points[i] = value;
    }
    return {meta, points};
  }

  function transportAge(meta, headers, rttMs) {
    const waited = headers.get('X-SEC-Frame-Wait-Ms');
    const waitMs = waited === null ? 0 : Number(waited);
    if (!finite(rttMs) || rttMs < 0 || !finite(waitMs) || waitMs < 0 || waitMs > rttMs + 20)
      throw Error('点云传输时间无效');
    const identity = headers.get('X-SEC-Frame-Id');
    if (identity !== null && Number(identity) !== meta.display_sequence) throw Error('点云序号不匹配');
    return meta.source_age_s + Math.max(0, rttMs - waitMs) / 1000;
  }

  class FrameHistory {
    constructor(windowSeconds = 1) { this.clear(); this.setWindow(windowSeconds); }
    clear() { this.identity = ''; this.latest = null; this.frames = []; this.ticks = []; }
    setWindow(value) {
      if (value !== 0 && value !== .5 && value !== 1) throw Error('Unsupported history window');
      if (value && this.latest && this.latest.meta.topic === RAW_TOPIC) throw Error('原始雷达坐标不能跨帧叠加');
      this.windowSeconds = value;
      this.frames = this.latest ? [this.latest] : [];
    }
    age(now) { return this.latest ? this.latest.age + Math.max(0, now - this.latest.received) / 1000 : null; }
    accept(packet, now, age) {
      if (!finite(now) || !finite(age) || age < 0 || age >= STALE_S) throw Error('点云已过期');
      const m = packet.meta, identity = [m.boot_id, m.stream_id, m.topic, m.frame_id].join('/');
      if (this.identity !== identity) this.clear();
      if (this.latest && (m.display_sequence <= this.latest.meta.display_sequence || m.seq <= this.latest.meta.seq)) return false;
      if (this.latest && m.stamp <= this.latest.meta.stamp) this.clear();
      if (m.topic === RAW_TOPIC) this.windowSeconds = 0;
      this.identity = identity;
      this.latest = {meta: m, points: packet.points, received: now, age};
      if (!this.windowSeconds) this.frames = [];
      this.frames.push(this.latest); this.ticks.push(now);
      this.ticks = this.ticks.filter(t => now - t <= 2000).slice(-40);
      this.trim(now);
      return true;
    }
    trim(now) {
      if (!this.latest) return;
      if (this.age(now) >= STALE_S) { this.clear(); return; }
      if (!this.windowSeconds) { this.frames = [this.latest]; return; }
      this.frames = this.frames.filter(f => this.latest.meta.stamp - f.meta.stamp <= this.windowSeconds &&
        f.age + Math.max(0, now - f.received) / 1000 <= this.windowSeconds);
      let points = this.frames.reduce((sum, f) => sum + f.meta.points, 0);
      while (points > MAX_HISTORY || this.frames.length > 20) points -= this.frames.shift().meta.points;
    }
    points(now) {
      this.trim(now);
      const merged = new Float32Array(this.frames.reduce((sum, f) => sum + f.points.length, 0));
      let offset = 0;
      for (const f of this.frames) { merged.set(f.points, offset); offset += f.points.length; }
      return merged;
    }
    receiveHz(now = this.latest ? this.latest.received : 0) {
      this.ticks = this.ticks.filter(t => now - t <= 2000);
      return this.ticks.length > 1 && this.ticks[this.ticks.length - 1] > this.ticks[0]
        ? (this.ticks.length - 1) * 1000 / (Math.max(now, this.ticks[this.ticks.length - 1]) - this.ticks[0]) : 0;
    }
  }

  function makeRenderer(canvas, win, lost) {
    const gl = canvas.getContext('webgl', {antialias: false, alpha: false, preserveDrawingBuffer: false});
    if (!gl) throw Error('浏览器未启用 WebGL，请启用硬件加速后刷新页面。');
    const vertex = [
      'attribute vec3 position; uniform vec3 center; uniform vec2 scale;',
      'uniform vec2 angles; uniform float pointSize; uniform vec3 color;',
      'uniform bool flatColor; varying vec3 tint;',
      'void main() {',
      'vec3 p = position - center;',
      'float a = cos(angles.x)*p.x - sin(angles.x)*p.y;',
      'float b = sin(angles.x)*p.x + cos(angles.x)*p.y;',
      'float v = sin(angles.y)*b + cos(angles.y)*p.z;',
      'float depth = cos(angles.y)*b - sin(angles.y)*p.z;',
      'gl_Position = vec4(a*scale.x, v*scale.y, clamp(depth*.005,-.99,.99),1.);',
      'gl_PointSize = pointSize;',
      'tint = flatColor ? color : mix(vec3(.25,.73,.72),vec3(1.,.79,.42),clamp((p.z+1.)/3.,0.,1.));',
      '}'
    ].join('\n');
    const fragment = 'precision mediump float; varying vec3 tint; void main(){gl_FragColor=vec4(tint,1.);}';
    function shader(type, text) {
      const value = gl.createShader(type); gl.shaderSource(value, text); gl.compileShader(value);
      if (!gl.getShaderParameter(value, gl.COMPILE_STATUS)) throw Error('无法初始化点云绘制，请刷新或检查浏览器图形设置。');
      return value;
    }
    const vs = shader(gl.VERTEX_SHADER, vertex), fs = shader(gl.FRAGMENT_SHADER, fragment), program = gl.createProgram();
    gl.attachShader(program, vs); gl.attachShader(program, fs); gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error('无法初始化点云绘制程序。');
    gl.deleteShader(vs); gl.deleteShader(fs); gl.useProgram(program);
    const buffer = gl.createBuffer(), at = gl.getAttribLocation(program, 'position'), uniforms = {};
    for (const name of ['center', 'scale', 'angles', 'pointSize', 'color', 'flatColor']) uniforms[name] = gl.getUniformLocation(program, name);
    let center = [0, 0, 0], scale = 1, zoom = 1, yaw = -.65, pitch = .75, alive = true;
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, 3, gl.FLOAT, false, 0, 0);
    gl.clearColor(.063, .149, .192, 1); gl.enable(gl.DEPTH_TEST);
    canvas.addEventListener('webglcontextlost', event => { event.preventDefault(); alive = false; lost(); });
    function draw(points) {
      if (!alive) return;
      const dpr = Math.min(win.devicePixelRatio || 1, 2), width = Math.max(1, canvas.clientWidth), height = Math.max(1, canvas.clientHeight);
      if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
        canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
      }
      gl.viewport(0, 0, canvas.width, canvas.height); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      if (!points.length) return;
      gl.uniform3fv(uniforms.center, center); gl.uniform2fv(uniforms.scale, [scale * zoom * height / width, scale * zoom]);
      gl.uniform2fv(uniforms.angles, [yaw, pitch]); gl.uniform1f(uniforms.pointSize, 2 * dpr);
      gl.uniform1i(uniforms.flatColor, 0); gl.bufferData(gl.ARRAY_BUFFER, points, gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.POINTS, 0, points.length / 3);
      gl.uniform1i(uniforms.flatColor, 1);
      const colors = [[.94, .59, .55], [.54, .84, .66], [.48, .73, .96]];
      for (let i = 0; i < 3; i++) {
        const end = center.slice(); end[i] += 1;
        gl.uniform3fv(uniforms.color, colors[i]); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([...center, ...end]), gl.DYNAMIC_DRAW);
        gl.drawArrays(gl.LINES, 0, 2);
      }
    }
    return {
      draw,
      fit(points) {
        if (!points.length) return;
        // Fit the current camera projection, including aspect ratio; retain every point.
        const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
        const axes = [[cy, -sy, 0], [sp * sy, sp * cy, cp], [cp * sy, cp * cy, -sp]];
        const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
        for (let i = 0; i < points.length; i += 3) {
          for (let j = 0; j < 3; j++) {
            const value = axes[j][0] * points[i] + axes[j][1] * points[i + 1] + axes[j][2] * points[i + 2];
            lo[j] = Math.min(lo[j], value); hi[j] = Math.max(hi[j], value);
          }
        }
        const mid = lo.map((v, i) => (v + hi[i]) / 2);
        center = [0, 1, 2].map(i => axes.reduce((sum, axis, j) => sum + axis[i] * mid[j], 0));
        const aspect = Math.max(1, canvas.clientWidth) / Math.max(1, canvas.clientHeight);
        scale = Math.min(1.7 * aspect / Math.max(2, hi[0] - lo[0]), 1.7 / Math.max(2, hi[1] - lo[1]));
        zoom = 1;
      },
      rotate(dx, dy) { yaw += dx * .007; pitch = Math.max(-1.55, Math.min(1.55, pitch + dy * .007)); },
      zoom(delta) { zoom = Math.max(.1, Math.min(30, zoom * Math.exp(-delta * .001))); },
      view(top) { yaw = top ? 0 : -.65; pitch = top ? Math.PI / 2 : .75; },
      close() { alive = false; gl.deleteBuffer(buffer); gl.deleteProgram(program); }
    };
  }

  function createApp(win) {
    const doc = win.document, $ = id => doc.getElementById(id), now = () => win.performance.now();
    const token = new URL(win.location.href).searchParams.get('token') || '';
    const back = new URL(win.location.href); back.port = '8902'; back.pathname = '/'; back.search = ''; back.hash = ''; back.searchParams.set('token', token); $('returnConsole').href = back.href;
    const history = new FrameHistory();
    let enabled = false, closed = false, busy = false, generation = 0, after = -1, controller = null, timer = null, renderer, fitUntil = null;
    let preferredHistory = 1;
    let shownPoints = new Float32Array(), drag = null;
    function status(label, message, mode = '') {
      $('streamState').textContent = label; $('message').textContent = message; $('statusDot').className = 'dot ' + mode;
    }
    function sourceMode(meta) {
      const raw = meta.topic === RAW_TOPIC, selection = $('accumulation');
      $('sourceCaption').textContent = raw ? '原始雷达坐标 · 非导航地图' : '里程计坐标 · 不改变导航地图';
      $('sourceDescription').textContent = raw
        ? '原始雷达点云，未去运动畸变。画面直接显示雷达坐标，不代表导航地图定位结果。'
        : '官方去畸变点云，使用机器狗的里程计坐标，不代表导航地图定位结果。';
      $('accumulationNote').textContent = raw
        ? '仅显示单帧：运动时不能直接拼接不同帧的雷达坐标。'
        : '默认叠加 1 秒，可改为 0.5 秒或单帧；移动物体可能留下最长约 1 秒的短暂轨迹。';
      selection.disabled = raw;
      for (const option of selection.options) option.disabled = raw && option.value !== '0';
      if (!raw && history.windowSeconds !== preferredHistory) history.setWindow(preferredHistory);
      selection.value = String(history.windowSeconds);
    }
    function placeholder(title, message) {
      $('placeholder').hidden = false;
      $('placeholder').querySelector('strong').textContent = title;
      $('placeholder').querySelector('p').textContent = message;
    }
    function clear() {
      history.clear(); shownPoints = new Float32Array(); after = -1; fitUntil = null;
      if (renderer) renderer.draw(shownPoints);
      $('sourceHz').textContent = '—'; $('receiveHz').textContent = '—'; $('pointCount').textContent = '0'; $('frameAge').textContent = '—'; $('sampleNote').textContent = '等待雷达数据';
    }
    function cancel() {
      generation++; if (timer !== null) win.clearTimeout(timer); timer = null;
      if (controller) controller.abort();
      clear();
    }
    function pause() {
      enabled = false; cancel(); $('startPreview').disabled = false; $('pausePreview').disabled = true;
      status('预览已暂停', '不再请求新数据，后台将在空闲后释放采集。');
      placeholder('雷达预览已暂停', '点击“开始预览”查看周围的三维结构。');
    }
    function draw() {
      const hadFrame = !!history.latest;
      shownPoints = history.points(now()); renderer.draw(shownPoints); $('pointCount').textContent = (shownPoints.length / 3).toLocaleString();
      if (hadFrame && !history.latest) expired();
      else if (history.latest && !shownPoints.length) {
        placeholder('等待下一帧点云', '短时叠加窗口内没有新数据，旧点已清除。');
        status('等待新数据', '正在等待下一帧点云。', 'waiting');
      } else if (history.latest) $('placeholder').hidden = true;
    }
    function expired() {
      clear(); placeholder('雷达数据已停更', '等待新数据，不继续显示过期点云。');
      status('等待新数据', '点云超过 1.5 秒未更新，旧画面已清除。', 'waiting');
    }
    function metrics() {
      if (!history.latest) return;
      const age = history.age(now());
      if (age >= STALE_S) {
        expired(); return;
      }
      $('frameAge').textContent = age.toFixed(2);
      $('sourceHz').textContent = history.latest.meta.source_hz.toFixed(1);
      $('receiveHz').textContent = history.receiveHz(now()).toFixed(1);
      draw();
    }
    try {
      renderer = makeRenderer($('cloudCanvas'), win, () => {
        enabled = false; cancel(); $('startPreview').disabled = true; $('pausePreview').disabled = true;
        status('图形绘制已中断', '浏览器图形上下文丢失，请刷新页面恢复。', 'error');
        placeholder('图形绘制已中断', '请刷新页面恢复。');
      });
      renderer.draw(shownPoints);
    } catch (error) {
      $('startPreview').disabled = true;
      status('无法显示三维点云', error.message, 'error'); placeholder('无法显示三维点云', error.message);
      return {destroy() {}, history};
    }
    async function poll() {
      if (closed || !enabled || doc.hidden || busy) return;
      busy = true; const epoch = generation, began = now(), requestedAfter = after;
      controller = new win.AbortController();
      const deadline = win.setTimeout(() => controller && controller.abort(), 3000);
      let retry = 100;
      try {
        const response = await win.fetch('/frame?after=' + encodeURIComponent(requestedAfter), {
          method: 'GET', headers: {'X-SEC-Token': token}, cache: 'no-store', signal: controller.signal
        });
        if (epoch !== generation || !enabled || doc.hidden || closed) return;
        if (response.status === 204) {
          if (!history.latest) status('等待雷达数据', '已开始接收，等待新鲜点云。', 'waiting');
          return;
        }
        if (!response.ok) throw Error('雷达连接暂不可用（' + response.status + '）');
        const buffer = await response.arrayBuffer();
        if (epoch !== generation || !enabled || doc.hidden || closed) return;
        const packet = decodeFrame(buffer), received = now(), age = transportAge(packet.meta, response.headers, received - began);
        const previousIdentity = history.identity;
        if (!history.accept(packet, received, age)) return;
        sourceMode(packet.meta);
        after = packet.meta.display_sequence;
        if (previousIdentity !== history.identity) fitUntil = received + 1000;
        shownPoints = history.points(received);
        if (fitUntil !== null && shownPoints.length) {
          renderer.fit(shownPoints);
          if (received >= fitUntil) fitUntil = null;
        }
        $('placeholder').hidden = true;
        status('正在接收', packet.meta.topic === RAW_TOPIC ? '原始点云 · 未去运动畸变' : '官方去畸变点云 · 仅供查看', 'live');
        $('sampleNote').textContent = packet.meta.sampled
          ? '原消息 ' + packet.meta.source_points.toLocaleString() + ' 槽位，本帧抽样 ' + packet.meta.points.toLocaleString() + ' 点参与绘制'
          : '本帧 ' + packet.meta.points.toLocaleString() + ' 点参与绘制';
        metrics();
      } catch (error) {
        if (epoch !== generation || !enabled || doc.hidden || closed) return;
        clear(); status('等待重新连接', error.name === 'AbortError' ? '数据请求超时，正在等待新的连接。' : error.message, 'waiting');
        placeholder('暂时没有实时点云', '连接恢复后只显示新数据。'); retry = 500;
      } finally {
        win.clearTimeout(deadline); controller = null; busy = false;
        if (!closed && enabled && !doc.hidden) timer = win.setTimeout(poll, Math.max(20, retry - (now() - began)));
      }
    }
    $('startPreview').onclick = () => {
      if (enabled || closed) return;
      enabled = true; cancel(); $('startPreview').disabled = true; $('pausePreview').disabled = false;
      status('正在连接', '正在等待新鲜雷达点云。', 'waiting');
      placeholder('正在连接雷达', '首次连接可能需要片刻，请稍候。');
      if (!doc.hidden) poll();
    };
    $('pausePreview').onclick = pause;
    $('fitView').onclick = () => { fitUntil = null; renderer.fit(shownPoints); draw(); };
    $('cloudCanvas').ondblclick = $('fitView').onclick;
    $('accumulation').onchange = () => {
      const selection = $('accumulation');
      if (selection.disabled) { selection.value = String(history.windowSeconds); return; }
      preferredHistory = Number(selection.value); history.setWindow(preferredHistory);
      fitUntil = null; shownPoints = history.points(now()); renderer.fit(shownPoints); draw();
    };
    function chooseView(top) {
      fitUntil = null; renderer.view(top); renderer.fit(shownPoints); draw();
      for (const [id, active] of [['view3d', !top], ['viewTop', top]]) {
        $(id).classList.toggle('selected', active); $(id).setAttribute('aria-pressed', String(active));
      }
      $('viewLabel').textContent = top ? '俯视视角' : '三维视角';
    }
    $('view3d').onclick = () => chooseView(false); $('viewTop').onclick = () => chooseView(true);
    const canvas = $('cloudCanvas');
    canvas.onpointerdown = event => { fitUntil = null; drag = [event.clientX, event.clientY]; canvas.setPointerCapture(event.pointerId); };
    canvas.onpointermove = event => {
      if (!drag) return;
      renderer.rotate(event.clientX - drag[0], event.clientY - drag[1]); drag = [event.clientX, event.clientY]; draw();
    };
    canvas.onpointerup = canvas.onpointercancel = () => { drag = null; };
    canvas.addEventListener('wheel', event => { event.preventDefault(); fitUntil = null; renderer.zoom(event.deltaY); draw(); }, {passive: false});
    function visibility() {
      if (doc.hidden) {
        cancel();
        if (enabled) { status('页面隐藏，已暂停拉取', '返回页面后重新等待新鲜数据。'); placeholder('已暂停拉取', '返回页面后恢复。'); }
      } else if (enabled) { status('正在重新连接', '正在等待新数据。', 'waiting'); if (!busy) poll(); }
    }
    doc.addEventListener('visibilitychange', visibility);
    const ticker = win.setInterval(() => { if (!closed && !doc.hidden) metrics(); }, 100);
    win.addEventListener('resize', draw);
    function destroy() {
      if (closed) return;
      closed = true; enabled = false; cancel(); win.clearInterval(ticker); renderer.close();
      doc.removeEventListener('visibilitychange', visibility); win.removeEventListener('resize', draw);
    }
    win.addEventListener('pagehide', destroy);
    return {destroy, history, tick: metrics};
  }
  return {decodeFrame, transportAge, FrameHistory, makeRenderer, createApp};
});
