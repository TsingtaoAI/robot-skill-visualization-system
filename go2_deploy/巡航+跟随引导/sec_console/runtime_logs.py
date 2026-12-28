"""Read-only runtime log archive, independent of navigation and heartbeat workers.

Only fixed log names under the SEC session root can be read. The collector
copies bounded increments; HTTP handlers read the local archive only.
"""
import json
from collections import OrderedDict
import re
import subprocess
import threading
import time
from pathlib import Path

from .log_window import EventWindow
from .storage import ApiError, atomic
from .transport import SshTransport, python_command

FILES = ('navigation_events.jsonl', 'motion_events.jsonl', 'controller_server.log',
         'planner_server.log', 'sec_heading_server.log', 'nav_launcher.log',
         'localizer.log', 'converter.log', 'feed.log', 'motion_gate.log')
SID = re.compile(r'^[A-Za-z0-9_-]{1,100}$')
RID = re.compile(r'^[a-f0-9]{32}$')
LABELS = {
    'planning_request': '收到目标，开始规划', 'planning_success': '路径规划完成',
    'goal_task_policy': '导航任务开始', 'pose': '移动反馈',
    'endpoint_review_started': '接近航点，开始定位复核',
    'endpoint_review_completed': '航点附近定位复核完成',
    'terminal_spin_started': '位置进入到点范围，开始调整朝向',
    'terminal_spin_completed': '朝向调整结束',
    'heading_correction_review_started': '定位发生修正，暂停转向复核',
    'heading_correction_review_completed': '复核通过，继续调整朝向',
    'arrival_verification_started': '开始最终到点检查',
    'arrival_verified': '到点检查结果', 'stop': '停车',
    'localization_pause': '定位暂停复核', 'localization_recovered': '定位恢复，继续任务',
    'obstacle_wait': '遇障等待', 'network_recovered': '数据连接恢复',
}


def tail(path, limit=1_000_000):
    if not path.is_file():
        return ''
    with path.open('rb') as f:
        size = f.seek(0, 2)
        f.seek(max(0, size - limit))
        data = f.read(limit)
    if size > limit:
        data = data.partition(b'\n')[2]
    return data.decode('utf-8', 'replace')


def events(path):
    rows = []
    for line in tail(path, 8_000_000).splitlines():
        try:
            row = json.loads(line)
            if isinstance(row, dict):
                rows.append(row)
        except ValueError:
            continue  # A concurrent writer may not have finished its last line.
    return rows


def readable(row):
    label = LABELS.get(row.get('event'), row.get('event', '运行事件'))
    message = row.get('message') or row.get('reason') or ''
    goal = row.get('goal') or {}
    if goal.get('name'):
        label += ' · ' + goal['name']
    if row.get('event') == 'pose':
        v = row.get('velocity') or [0, 0, 0]
        message = '指令速度 %.2f m/s，转速 %.2f rad/s' % (v[0], v[-1])
    error = row.get('error')
    if isinstance(error, dict) and 'distance_m' in error:
        message += '；位置误差 %.1f cm，朝向误差 %.1f°' % (
            error['distance_m'] * 100, abs(error.get('yaw_rad', 0)) * 57.29578)
    correction = row.get('correction') or {}
    if row.get('event') != 'pose' and correction.get('translation_m') is not None:
        message += '；定位修正 %.1f cm' % (correction['translation_m'] * 100)
    pose = row.get('map_pose')
    if pose and goal.get('x') is not None and goal.get('y') is not None:
        import math
        message += '；地图估计距目标 %.1f cm' % (100 * math.hypot(pose[0]-goal['x'], pose[1]-goal['y']))
    return dict(time=row.get('wall_time'), event=row.get('event'),
                run_id=row.get('run_id'), text=label + ('：' + str(message) if message else ''), raw=row)


def redact(text):
    text = re.sub(r'(?i)([?&]token=)[^\s&"\']+', r'\1[REDACTED]', text)
    text = re.sub(r'(?i)(Bearer\s+)[A-Za-z0-9._-]+', r'\1[REDACTED]', text)
    return re.sub(r'\bsk-[A-Za-z0-9_-]{12,}', '[REDACTED]', text)


class RuntimeLogs:
    def __init__(self, robot):
        self.robot = robot
        self.root = robot.store.root / 'runtime_logs'
        self.root.mkdir(parents=True, exist_ok=True)
        mux = robot.store.root / 'logs_ssh_mux'
        mux.mkdir(mode=0o700, exist_ok=True)
        self.transport = SshTransport(robot.host, mux)
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.requested = None
        self.requested_at = None
        self.last_collect = None
        self.last_collected_ids = ()
        try:
            self.index = json.loads((self.root / 'index.json').read_text())
        except (OSError, ValueError):
            self.index = {}
        self.error = None
        self.last_sync = 0
        self.last_discovery = 0
        self.event_windows = OrderedDict()
        self.event_lock = threading.Lock()

    def start(self):
        self.thread = threading.Thread(target=self.loop, name='sec-log-archive', daemon=True)
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(1)

    def loop(self):
        while not self.stop_event.is_set():
            try:
                if self.collection_due():
                    self.collect()
                    with self.lock:
                        self.error = None
                        self.last_sync = time.time()
            except Exception:
                # Do not expose SSH command strings, credentials or config values.
                with self.lock:
                    self.error = '机器狗日志暂时无法同步；已保存的历史日志仍可查看'
            self.stop_event.wait(3)

    def collection_due(self):
        current = dict(self.robot.navigation.current or {})
        now = time.monotonic()
        with self.lock:
            wanted, requested_at = self.requested, self.requested_at
            viewed = requested_at is not None and now - requested_at < 15
            ids = tuple(dict.fromkeys(s for s in (current.get('id'), wanted)
                                     if s and SID.fullmatch(s)))
            return (self.last_collect is None or now - self.last_collect >= 30
                    or now - self.last_discovery >= 30
                    or ids != self.last_collected_ids
                    or bool(ids) and (bool(current.get('active')) or viewed))

    def collect(self):
        current = dict(self.robot.navigation.current or {})
        with self.lock:
            wanted = self.requested
        ids = [s for s in (current.get('id'), wanted) if s and SID.fullmatch(s)]
        ids = list(dict.fromkeys(ids))
        offsets = {}
        for sid in ids:
            p = self.root / sid
            p.mkdir(exist_ok=True)
            offsets[sid] = {name: (p / name).stat().st_size if (p / name).exists() else 0 for name in FILES}
        discover = time.monotonic() - self.last_discovery > 30
        # Parameters are encoded as data, never interpolated into a shell command.
        args = dict(root=self.robot.remote + '/live_sessions',
                    offsets=offsets, files=FILES, discover=discover)
        code = '''import json,base64,re
from pathlib import Path
a=json.loads(PARAMS)
root=Path(a['root']).resolve(); result={'sessions':[], 'chunks':[]}
if a['discover'] and root.is_dir():
 for p in sorted(root.glob('nav_*'),key=lambda p:p.stat().st_mtime,reverse=True)[:100]:
  if p.is_dir() and not p.is_symlink(): result['sessions'].append({'id':p.name,'modified':p.stat().st_mtime})
for sid, offsets in a['offsets'].items():
 p=(root/sid).resolve()
 if p.parent!=root: continue
 for name in a['files']:
  f=p/name
  if not f.is_file() or f.is_symlink(): continue
  size=f.stat().st_size; offset=offsets[name]; reset=size<offset
  if reset: offset=0
  with f.open('rb') as stream:
   stream.seek(offset); data=stream.read(131072)
  result['chunks'].append({'session':sid,'file':name,'offset':offset,'reset':reset,'size':size,'data':base64.b64encode(data).decode()})
print(json.dumps(result))
'''.replace('PARAMS', repr(json.dumps(args)))
        result = json.loads(self.transport.run(python_command(code), timeout=6))
        import base64
        with self.lock:
            changed = False
            for item in result.get('sessions', []):
                if SID.fullmatch(item['id']):
                    previous = self.index.get(item['id'], {})
                    merged = dict(previous, **item)
                    if merged != previous:
                        self.index[item['id']] = merged
                        changed = True
            for item in result['chunks']:
                sid, name = item['session'], item['file']
                if sid not in ids or name not in FILES:
                    continue
                path = self.root / sid / name
                data = base64.b64decode(item['data'])
                if item['reset'] and path.exists():
                    path.replace(path.with_suffix(path.suffix + '.previous'))
                if data or not path.exists():
                    with path.open('ab') as f:
                        f.write(data)
                meta = self.index.setdefault(sid, dict(id=sid, modified=time.time()))
                files = meta.setdefault('files', {})
                progress = dict(copied=path.stat().st_size, total=item['size'])
                if files.get(name) != progress:
                    files[name] = progress
                    changed = True
            if changed:
                atomic(self.root / 'index.json', self.index)
            self.last_collect = time.monotonic()
            self.last_collected_ids = tuple(ids)
        if discover:
            self.last_discovery = time.monotonic()

    def event_rows(self, sid):
        # At most two session tails in memory. Serialize concurrent readers;
        # the collector continues independently and never waits for this lock.
        with self.event_lock:
            window = self.event_windows.pop(sid, None) or EventWindow()
            self.event_windows[sid] = window
            while len(self.event_windows) > 2:
                self.event_windows.popitem(last=False)
            return window.read(self.root / sid / 'navigation_events.jsonl')

    def query(self, body):
        sid = body.get('session_id')
        rid = body.get('run_id')
        source = body.get('source', 'events')
        if sid and (not isinstance(sid, str) or not SID.fullmatch(sid)):
            raise ApiError(400, 'invalid_session', '无效会话编号')
        if rid and (not isinstance(rid, str) or not RID.fullmatch(rid)):
            raise ApiError(400, 'invalid_run', '无效任务编号')
        if source not in ('events', 'raw_events', 'console', *FILES):
            raise ApiError(400, 'invalid_source', '无效日志来源')
        with self.lock:
            if not self.index and (self.root / 'index.json').exists():
                self.index = json.loads((self.root / 'index.json').read_text())
            sessions = sorted(self.index.values(), key=lambda x: x.get('modified', 0), reverse=True)
            sid = sid or (self.robot.navigation.current or {}).get('id') or (sessions[0]['id'] if sessions else None)
            if sid:
                self.requested = sid
                self.requested_at = time.monotonic()
            last_sync, error = self.last_sync, self.error
            info = json.loads(json.dumps(self.index.get(sid, {})))
        rows = self.event_rows(sid) if sid else []
        compact = body.get('compact') is True
        runs = {}
        pending_goal = None
        for row in rows:
            if row.get('goal'):
                pending_goal = row['goal'].get('name')
            run = row.get('run_id')
            if run:
                item = runs.setdefault(run, dict(id=run, started_at=row.get('wall_time'), goal=pending_goal, result='记录中'))
                if row.get('event') == 'stop':
                    item['result'] = row.get('message', '已停车')
        selected = [r for r in rows if not rid or r.get('run_id') == rid]
        # Keep the timeline useful: one movement sample every two seconds,
        # retaining every transition, stop and error. Raw view keeps all samples.
        timeline, last_pose = [], 0
        for row in selected if source == 'events' or not compact else ():
            if row.get('event') == 'pose':
                stamp = row.get('wall_time', 0)
                if stamp - last_pose < 2:
                    continue
                last_pose = stamp
            entry = readable(row)
            if compact:
                entry.pop('raw', None)
            timeline.append(entry)
        text = ''
        if source == 'raw_events':
            text = '\n'.join(json.dumps(r, ensure_ascii=False) for r in selected[-2000:])
        elif source == 'console':
            # Local stdout/stderr only. Fixed unit names, no shell and bounded output.
            p = subprocess.run(['journalctl', '--user', '-u', 'sec-console.service',
                '-u', 'sec-inspection.service', '-u', 'sec-voice.service', '-u', 'sec-camera.service',
                '-n', '250', '--no-pager', '-o', 'short-iso'], capture_output=True, text=True, timeout=2)
            text = p.stdout if p.returncode == 0 else '暂时无法读取本机服务输出'
        elif source in FILES and sid:
            text = tail(self.root / sid / source, 250_000)
        return dict(session_id=sid, sessions=sessions, runs=list(runs.values())[::-1],
                    timeline=timeline[-1000:], text=redact(text), source=source, last_sync=last_sync,
                    error=error, archive=info, cached=True,
                    note='原始组件输出属于整个定位会话；单次任务筛选用于执行过程及导航事件。历史超长日志显示末尾，原文件保留在本机归档。')
