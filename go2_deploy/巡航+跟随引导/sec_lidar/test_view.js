// Deterministic protocol and DOM fixtures; no real network or robot access.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {JSDOM, VirtualConsole} = require('jsdom');
const viewer = require('./web/view.js');

function packet(overrides = {}, coordinates = [1, 2, 3, 4, 5, 6]) {
  const meta = {protocol: 1, kind: 'frame', boot_id: 'boot-a', stream_id: 'stream-a',
    topic: '/utlidar/cloud_deskewed', frame_id: 'odom', seq: 1, display_sequence: 1, stamp: 10, points: coordinates.length / 3,
    source_points: coordinates.length / 3, source_hz: 15, source_age_s: .03, sampled: false, ...overrides};
  const header = new TextEncoder().encode(JSON.stringify(meta));
  const raw = new ArrayBuffer(8 + header.length + coordinates.length * 4), v = new DataView(raw);
  v.setUint32(0, header.length, true); v.setUint32(4, coordinates.length * 4, true);
  new Uint8Array(raw, 8, header.length).set(header);
  coordinates.forEach((x, i) => v.setFloat32(8 + header.length + i * 4, x, true));
  return raw;
}
function decoded(overrides = {}, coordinates) { return viewer.decodeFrame(packet(overrides, coordinates)); }
function headers(values = {}) { return {get: name => Object.hasOwn(values, name) ? values[name] : null}; }
function response(raw, extra = {}) {
  return {status: 200, ok: true, headers: headers(extra), arrayBuffer: async () => raw};
}

function protocolTests() {
  const valid = decoded();
  assert.deepEqual(Array.from(valid.points), [1, 2, 3, 4, 5, 6]);
  assert.equal(decoded({topic: '/utlidar/cloud', frame_id: 'utlidar_lidar'}).meta.frame_id, 'utlidar_lidar');
  assert.equal(decoded({source_points: 200000}).meta.source_points, 200000);
  for (const changes of [
    {protocol: 2}, {frame_id: 'map'}, {boot_id: ''}, {stream_id: '../x'},
    {topic: undefined}, {topic: '/utlidar/cloud'}, {frame_id: 'utlidar_lidar'}, {topic: '/unknown'},
    {points: 6001}, {points: 2.5}, {source_points: 1}, {source_points: 200001},
    {seq: 0}, {display_sequence: '1'}, {stamp: -1}, {source_hz: null},
    {source_age_s: -1}, {sampled: 0}, {kind: 'waiting'}
  ]) assert.throws(() => decoded(changes), JSON.stringify(changes));
  assert.throws(() => decoded({}, [NaN, 0, 0]));
  assert.throws(() => decoded({}, [Infinity, 0, 0]));
  assert.throws(() => decoded({}, [1000001, 0, 0]));
  assert.throws(() => viewer.decodeFrame(packet().slice(0, -1)));
  const oversized = packet(); new DataView(oversized).setUint32(0, 9000, true);
  assert.throws(() => viewer.decodeFrame(oversized));
  assert.throws(() => decoded({padding: 'x'.repeat(4096)}), 'metadata must fit protocol limit');
  const mismatch = packet(); new DataView(mismatch).setUint32(4, 999999, true);
  assert.throws(() => viewer.decodeFrame(mismatch));
  assert.equal(viewer.transportAge({source_age_s: .1, display_sequence: 1}, headers(), 400), .5);
  assert(Math.abs(viewer.transportAge({source_age_s: .1, display_sequence: 1}, headers({'X-SEC-Frame-Wait-Ms': '300', 'X-SEC-Frame-Id': '1'}), 500) - .3) < 1e-10);
  for (const value of ['NaN', '-1', '1000'])
    assert.throws(() => viewer.transportAge(valid.meta, headers({'X-SEC-Frame-Wait-Ms': value}), 100));
  assert.throws(() => viewer.transportAge(valid.meta, headers({'X-SEC-Frame-Id': '2'}), 100));
}

function historyTests() {
  const history = new viewer.FrameHistory(.5), points = Array(6000 * 3).fill(1);
  for (let i = 0; i < 12; i++)
    assert(history.accept(decoded({seq: i + 1, display_sequence: i + 1, stamp: 10 + i * .01}, points), 1000 + i * 10, .02));
  assert.equal(history.points(1120).length, 30000 * 3, 'accumulation must remain bounded');
  assert.equal(history.frames.length, 5);
  assert.equal(history.receiveHz(), 100, 'frequency counts distinct data arrivals');
  history.points(1120); history.points(1120);
  assert.equal(history.receiveHz(), 100, 'redraws must not count as arrivals');
  assert(history.receiveHz(1200) < 100, 'receive frequency includes gaps since the latest frame');
  assert.equal(history.accept(decoded({seq: 4, display_sequence: 4, stamp: 10.2}), 1130, .02), false);
  assert.equal(history.latest.meta.seq, 12, 'old replies cannot replace current points');
  history.accept(decoded({stream_id: 'stream-b', seq: 1, display_sequence: 1, stamp: 1}), 1140, .02);
  assert.equal(history.frames.length, 1, 'new source clears old coordinate history');
  assert.equal(history.latest.meta.display_sequence, 1, 'new source permits reset display sequence');
  history.accept(decoded({stream_id: 'stream-b', seq: 2, display_sequence: 2, stamp: .5}), 1150, .02);
  assert.equal(history.frames.length, 1, 'source clock regression must clear history');
  history.accept(decoded({boot_id: 'boot-b', seq: 1, display_sequence: 1, stamp: 10}), 1160, .02);
  assert.equal(history.frames.length, 1, 'new boot cannot mix odom coordinates');
  assert.equal(history.points(1700).length, 0, 'history expires by local duration, independently of source time');
  assert(history.latest, 'latest freshness has its own conservative limit');
  assert.equal(history.points(2800).length, 0); assert.equal(history.latest, null);
  assert.throws(() => history.accept(decoded(), 3000, 1.5));
  history.setWindow(0);
  history.accept(decoded(), 3000, .02);
  history.accept(decoded({seq: 2, display_sequence: 2, stamp: 10.1}), 3100, .02);
  assert.equal(history.points(3100).length, 6, 'single-frame mode does not accumulate');

  const raw = {topic: '/utlidar/cloud', frame_id: 'utlidar_lidar'};
  history.setWindow(.5);
  history.accept(decoded({...raw, seq: 3, display_sequence: 3, stamp: 10.2}), 3200, .02);
  assert.equal(history.frames.length, 1, 'coordinate/topic change clears old history');
  assert.equal(history.windowSeconds, 0, 'raw coordinates force single-frame mode');
  assert.throws(() => history.setWindow(.5), 'raw mode must reject history even outside the DOM');
  assert.throws(() => history.setWindow(1), 'raw coordinates cannot use the new one-second history either');
  history.accept(decoded({...raw, seq: 4, display_sequence: 4, stamp: 10.3}), 3300, .02);
  assert.equal(history.points(3300).length, 6, 'raw data is never accumulated');
  assert.deepEqual(Array.from(history.points(3300)), [1, 2, 3, 4, 5, 6], 'raw coordinates must remain unchanged');
  history.accept(decoded({seq: 5, display_sequence: 5, stamp: 10.4}), 3400, .02);
  assert.equal(history.frames.length, 1, 'deskewed coordinates cannot include prior raw data');
  history.setWindow(.5);
  history.accept(decoded({seq: 6, display_sequence: 6, stamp: 10.5}), 3500, .02);
  assert.equal(history.points(3500).length, 12, 'deskewed history remains available');

  const oneSecond = new viewer.FrameHistory();
  assert.equal(oneSecond.windowSeconds, 1, 'default deskewed history is one second');
  for (let i = 0; i <= 20; i++)
    oneSecond.accept(decoded({seq: i + 1, display_sequence: i + 1, stamp: 10 + i * .05}), 1000 + i * 50, .02);
  assert.equal(oneSecond.frames.length, 20, 'one-second history is not truncated at eight frames');
  assert.equal(oneSecond.frames[0].meta.seq, 2, 'local age removes frames older than one second');
  assert(oneSecond.frames.some(f => f.received < 1500), 'history actually retains frames older than half a second');
  assert.equal(oneSecond.points(3000).length, 0, 'one-second accumulation also expires without new frames');
  oneSecond.clear();
  oneSecond.accept(decoded(), 4000, .02);
  oneSecond.accept(decoded({seq: 2, display_sequence: 2, stamp: 11.01}), 4010, .02);
  assert.equal(oneSecond.frames.length, 1, 'source stamp independently bounds the one-second history');
  for (let i = 0; i < 10; i++)
    oneSecond.accept(decoded({seq: i + 3, display_sequence: i + 3, stamp: 11.02 + i * .05}, points), 4020 + i * 50, .02);
  assert.equal(oneSecond.points(4470).length, 30000 * 3, 'one-second history still obeys the total point cap');
}

function graphicsFixture() {
  const uniforms = {}, calls = [];
  const gl = new Proxy({
    POINTS: 0, LINES: 1,
    getShaderParameter: () => true, getProgramParameter: () => true, getAttribLocation: () => 0,
    getUniformLocation: (_, name) => name,
    uniform3fv: (key, value) => { uniforms[key] = Array.from(value); },
    uniform2fv: (key, value) => { uniforms[key] = Array.from(value); },
    drawArrays: (mode, start, count) => calls.push({mode, start, count})
  }, {get: (obj, key) => key in obj ? obj[key] : key.toUpperCase() === key ? 1 : () => ({})});
  return {gl, uniforms, calls};
}

function projectedPoint(point, uniforms) {
  const [yaw, pitch] = uniforms.angles, q = point.map((v, i) => v - uniforms.center[i]);
  const right = [Math.cos(yaw), -Math.sin(yaw), 0];
  const up = [Math.sin(pitch) * Math.sin(yaw), Math.sin(pitch) * Math.cos(yaw), Math.cos(pitch)];
  return [right, up].map((axis, i) => axis.reduce((sum, value, j) => sum + value * q[j], 0) * uniforms.scale[i]);
}

function rendererTests() {
  const g = graphicsFixture(), canvas = {
    clientWidth: 890, clientHeight: 492, getContext: () => g.gl, addEventListener() {}
  };
  const renderer = viewer.makeRenderer(canvas, {devicePixelRatio: 1}, () => {});
  const cube = [];
  for (const x of [-10, 10]) for (const y of [-10, 10]) for (const z of [-10, 10]) cube.push(x, y, z);
  const translated = cube.map((value, i) => value + [1000, -2400, 300][i % 3]);
  const cases = [cube, translated, [-.3, -.3, -.3, .3, .3, .3, 20, 0, 0], [3, 4, 5]];
  function assertFits(points) {
    const coords = new Float32Array(points), original = Array.from(coords);
    g.calls.length = 0; renderer.fit(coords); renderer.draw(coords);
    assert.deepEqual(Array.from(coords), original, 'fit cannot crop, rescale, or mutate source coordinates');
    assert.equal(g.calls[0].count, points.length / 3, 'all input points reach the renderer');
    for (let i = 0; i < coords.length; i += 3) {
      const ndc = projectedPoint(Array.from(coords.slice(i, i + 3)), g.uniforms);
      assert(ndc.every(v => Number.isFinite(v) && Math.abs(v) <= .850001),
        'rotated/projected point must fit with margin: ' + JSON.stringify(ndc));
    }
    assert(Math.abs(g.uniforms.scale[0] * canvas.clientWidth - g.uniforms.scale[1] * canvas.clientHeight) < 1e-6,
      'horizontal and vertical units must have the same pixel scale');
  }
  for (const dimensions of [[890, 492], [320, 640], [1200, 300]]) {
    [canvas.clientWidth, canvas.clientHeight] = dimensions;
    renderer.view(false); cases.forEach(assertFits);
    renderer.rotate(113, -84); cases.forEach(assertFits);
    renderer.view(true); cases.forEach(assertFits);
  }
  renderer.close();
}

function fixture(noWebgl = false) {
  const errors = [], vc = new VirtualConsole();
  vc.on('jsdomError', error => errors.push(error));
  const dom = new JSDOM(fs.readFileSync(path.join(__dirname, 'web/index.html'), 'utf8'), {
    url: 'http://console.invalid:8912/?token=fixture', pretendToBeVisual: true, virtualConsole: vc
  });
  const w = dom.window, timeouts = new Map(), intervals = new Map(), requests = [];
  let clock = 1000, id = 0, hidden = false;
  Object.defineProperty(w.document, 'hidden', {get: () => hidden, configurable: true});
  Object.defineProperty(w.performance, 'now', {value: () => clock});
  w.setTimeout = (fn, delay) => { const key = ++id; timeouts.set(key, {fn, at: clock + delay}); return key; };
  w.clearTimeout = key => timeouts.delete(key);
  w.setInterval = fn => { const key = ++id; intervals.set(key, fn); return key; };
  w.clearInterval = key => intervals.delete(key);
  const g = graphicsFixture();
  w.HTMLCanvasElement.prototype.getContext = () => noWebgl ? null : g.gl;
  Object.defineProperty(w.HTMLCanvasElement.prototype, 'clientWidth', {get: () => 890});
  Object.defineProperty(w.HTMLCanvasElement.prototype, 'clientHeight', {get: () => 492});
  w.HTMLCanvasElement.prototype.setPointerCapture = () => {};
  w.fetch = (url, options) => new Promise((resolve, reject) => {
    const item = {url, options, resolve, reject, settled: false};
    requests.push(item);
    // Keep abort resolution controllable: exercise late replies after pause.
  });
  const app = viewer.createApp(w), $ = key => w.document.getElementById(key);
  async function flush() { for (let i = 0; i < 6; i++) await new Promise(resolve => setImmediate(resolve)); }
  async function advance(ms) {
    clock += ms;
    for (const fn of intervals.values()) fn();
    for (const [key, task] of Array.from(timeouts)) if (task.at <= clock) { timeouts.delete(key); task.fn(); }
    await flush();
  }
  async function reply(index, raw = packet(), extra = {}) {
    requests[index].settled = true; requests[index].resolve(response(raw, extra)); await flush();
  }
  return {w, $, app, requests, errors, intervals, timeouts, flush, advance, reply,
    setHidden(value) { hidden = value; w.document.dispatchEvent(new w.Event('visibilitychange')); },
    draws: () => g.calls.length, uniforms: g.uniforms,
    close() { app.destroy(); w.close(); }};
}

async function domTests() {
  const f = fixture();
  try {
    assert.equal(f.requests.length, 0, 'opening page is passive');
    assert.match(f.$('returnConsole').href, /:8902\/\?token=fixture$/);
    assert.equal(f.$('accumulation').value, '1', 'default preference is one-second deskewed history');
    assert(f.$('accumulation').disabled, 'history choice waits for actual source metadata');
    assert.equal(f.$('sourceCaption').textContent, '等待数据来源 · 非导航地图');
    f.$('startPreview').click(); await f.flush();
    assert.equal(f.requests.length, 1);
    assert.equal(f.requests[0].options.method, 'GET');
    assert.equal(f.requests[0].options.headers['X-SEC-Token'], 'fixture');
    await f.advance(300);
    assert.equal(f.requests.length, 1, 'only one outstanding request');
    const rawMode = {topic: '/utlidar/cloud', frame_id: 'utlidar_lidar'};
    await f.reply(0, packet(rawMode), {'X-SEC-Frame-Wait-Ms': '300', 'X-SEC-Frame-Id': '1'});
    assert.equal(f.$('streamState').textContent, '正在接收');
    assert.equal(f.$('pointCount').textContent, '2');
    assert.equal(f.$('sourceHz').textContent, '15.0');
    assert.match(f.$('message').textContent, /未去运动畸变/);
    assert.match(f.$('accumulationNote').textContent, /不能直接拼接/);
    assert(f.$('accumulation').querySelector('option[value="0.5"]').disabled);
    assert(f.$('accumulation').querySelector('option[value="1"]').disabled);
    f.$('accumulation').value = '0.5';
    f.$('accumulation').dispatchEvent(new f.w.Event('change'));
    assert.equal(f.$('accumulation').value, '0', 'disabled history cannot be enabled by stale UI event');
    await f.advance(100);
    assert.equal(f.requests.length, 2);
    await f.reply(1, packet({...rawMode, seq: 2, display_sequence: 2, stamp: 10.1}));
    assert.equal(f.$('receiveHz').textContent, '10.0');
    assert.equal(f.$('pointCount').textContent, '2', 'raw stream stays single frame');
    const ticks = f.app.history.ticks.length;
    f.$('viewTop').click(); f.$('fitView').click();
    assert.equal(f.$('viewTop').getAttribute('aria-pressed'), 'true');
    assert.equal(f.app.history.ticks.length, ticks);
    await f.advance(100);
    assert.equal(f.requests.length, 3);
    f.setHidden(true); await f.flush();
    assert(f.requests[2].options.signal.aborted, 'hidden page cancels request');
    assert.equal(f.$('pointCount').textContent, '0');
    await f.reply(2, packet({seq: 3, display_sequence: 3, stamp: 10.2}));
    assert.equal(f.$('pointCount').textContent, '0', 'late hidden reply discarded');
    await f.advance(2000); assert.equal(f.requests.length, 3, 'hidden page cannot renew demand');
    f.setHidden(false); await f.flush();
    assert.equal(f.requests.length, 4);
    await f.reply(3, packet({stream_id: 'new-stream'}));
    assert.equal(f.$('pointCount').textContent, '2');
    assert.equal(f.$('sourceCaption').textContent, '里程计坐标 · 不改变导航地图');
    assert(!f.$('accumulation').disabled, 'actual deskewed frame enables optional history');
    assert(!f.$('accumulation').querySelector('option[value="0.5"]').disabled);
    assert(!f.$('accumulation').querySelector('option[value="1"]').disabled);
    assert.equal(f.app.history.windowSeconds, 1, 'actual deskewed metadata restores the one-second preference');
    f.$('accumulation').value = '0.5';
    f.$('accumulation').dispatchEvent(new f.w.Event('change'));
    assert.equal(f.app.history.windowSeconds, .5);
    await f.advance(100);
    assert.equal(f.requests.length, 5);
    await f.advance(1600);
    assert.equal(f.$('pointCount').textContent, '0', 'stale geometry cleared while request hangs');
    assert.match(f.$('streamState').textContent, /等待/);
    f.$('pausePreview').click();
    assert(f.requests[4].options.signal.aborted);
    await f.reply(4, packet({stream_id: 'new-stream', seq: 2, display_sequence: 2, stamp: 10.1}));
    await f.advance(1000);
    assert.equal(f.requests.length, 5);
    assert.equal(f.$('pointCount').textContent, '0', 'pause cannot be undone by late reply');
    f.$('startPreview').click(); await f.flush();
    assert.equal(f.requests.length, 6);
    await f.reply(5, packet({frame_id: 'map'}));
    assert.equal(f.$('pointCount').textContent, '0');
    assert.equal(f.$('streamState').textContent, '等待重新连接');
    assert(f.requests.every(r => new URL(r.url, f.w.location.href).pathname === '/frame' && r.options.method === 'GET'));
    assert.deepEqual(f.errors, []);
    assert(f.draws() > 0);
    f.app.destroy();
    assert.equal(f.intervals.size, 0);
    assert.equal(f.timeouts.size, 0);
  } finally { f.close(); }
  const unavailable = fixture(true);
  try {
    assert(unavailable.$('startPreview').disabled);
    assert.match(unavailable.$('message').textContent, /WebGL/);
    assert.equal(unavailable.requests.length, 0);
    assert.deepEqual(unavailable.errors, []);
  } finally { unavailable.close(); }
}

async function warmupFitTests() {
  const small = [-.1, -.1, -.1, .1, .1, .1], large = [-10, -10, -10, 10, 10, 10], far = [-100, -100, -100, 100, 100, 100];
  const f = fixture();
  try {
    f.$('startPreview').click(); await f.flush(); await f.reply(0, packet({}, small));
    assert.equal(f.app.history.windowSeconds, 1);
    const initialScale = f.uniforms.scale[1];
    await f.advance(300);
    await f.reply(1, packet({seq: 2, display_sequence: 2, stamp: 10.3}, large));
    assert(f.uniforms.scale[1] < initialScale, 'early environment frames must expand the first-frame view');
    for (let index = 2; index <= 5; index++) {
      await f.advance(200);
      await f.reply(index, packet({seq: index + 1, display_sequence: index + 1, stamp: 10.3 + (index - 1) * .2}, large));
    }
    const stable = {center: f.uniforms.center.slice(), scale: f.uniforms.scale.slice()};
    await f.advance(100);
    await f.reply(6, packet({seq: 7, display_sequence: 7, stamp: 11.2}, far));
    assert.deepEqual(f.uniforms.center, stable.center, 'camera stops following bounds after the initial second');
    assert.deepEqual(f.uniforms.scale, stable.scale, 'steady streaming must not continually zoom');
    f.$('fitView').click();
    assert(f.uniforms.scale[1] < stable.scale[1], 'manual fit remains available after warmup');
    f.$('viewTop').click();
    const displayed = f.app.history.points(2200);
    for (let i = 0; i < displayed.length; i += 3)
      assert(projectedPoint(Array.from(displayed.slice(i, i + 3)), f.uniforms).every(v => Math.abs(v) <= .850001),
        'changing view re-fits current displayed points');
    await f.advance(100);
    await f.reply(7, packet({stream_id: 'restart-stream', seq: 1, display_sequence: 1, stamp: 1}, small));
    assert(f.uniforms.scale[1] > stable.scale[1], 'source restart starts a new fit period');
    assert.equal(f.app.history.frames.length, 1, 'restart also clears old coordinate history');
    assert.deepEqual(f.errors, []);
  } finally { f.close(); }

  for (const action of ['zoom', 'rotate', 'fit']) {
    const user = fixture();
    try {
      user.$('startPreview').click(); await user.flush(); await user.reply(0, packet({}, small));
      const canvas = user.$('cloudCanvas');
      if (action === 'zoom') canvas.dispatchEvent(new user.w.WheelEvent('wheel', {deltaY: -200, cancelable: true}));
      if (action === 'rotate') {
        canvas.onpointerdown({clientX: 10, clientY: 10, pointerId: 1});
        canvas.onpointermove({clientX: 60, clientY: 40});
        canvas.onpointerup();
      }
      if (action === 'fit') user.$('fitView').click();
      const chosen = {center: user.uniforms.center.slice(), scale: user.uniforms.scale.slice(), angles: user.uniforms.angles.slice()};
      await user.advance(100);
      await user.reply(1, packet({seq: 2, display_sequence: 2, stamp: 10.1}, large));
      for (const name of ['center', 'scale', 'angles'])
        assert.deepEqual(user.uniforms[name], chosen[name], 'manual ' + action + ' must end warmup immediately');
      assert.deepEqual(user.errors, []);
    } finally { user.close(); }
  }
}

(async () => {
  protocolTests(); historyTests(); rendererTests(); await domTests(); await warmupFitTests();
  console.log('PASS lidar: protocol validation, one-second bounded history/raw guard, aspect-aware rotated fit without cropping, warmup/stable/manual camera behavior, stream resets, passive opening, one request, hidden/pause/stale guards, no motion calls, graceful WebGL failure');
})().catch(error => { console.error(error); process.exitCode = 1; });
