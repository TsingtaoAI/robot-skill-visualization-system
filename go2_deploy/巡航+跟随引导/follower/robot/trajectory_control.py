"""On-demand observation and recorded-trail controls over existing SSH transport."""
import argparse,base64,fcntl,json,os,select,struct,subprocess,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value));tmp.replace(path)

def alive(ref):
    try:
        argv=(Path('/proc')/str(ref['pid'])/'cmdline').read_bytes().split(b'\0')
        return str(ROOT/'run_trajectory_observation.py').encode() in argv and ref['session'].encode() in argv
    except (OSError,KeyError):return False

def trial_status(run):
    try:
        report = json.loads((run/'trial_status.json').read_text())
    except (OSError, ValueError):
        return {'active': False}
    try:
        pid = int((run/'trial.pid').read_text())
        argv = (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')
        active = (
            str(ROOT/'run_follow_trial.py').encode() in argv
            and str(run/'STOP_TRIAL').encode() in argv
            and (b'--paper' in argv or b'--recorded-trail' in argv)
        )
    except (OSError, ValueError):
        active = False
    result = {key: report[key] for key in ('state','result','observation_reason','distance_m','elapsed_s')
              if key in report}
    result['active'] = active
    if not active and result.get('state') in ('starting', 'running'):
        result.update(state='stopped',result='trial_start_failed' if report['state']=='starting' else 'trial_exited')
    return result

def start_trial(run, sid, request):
    if trial_status(run)['active']:
        raise ValueError('跟随正在运行')
    if request.get('confirmed_clear') is not True:
        raise ValueError('请在现场确认跟随区域')
    if json.loads((ROOT/'config/trajectory_observation.json').read_text()).get('motion_enabled') is not True:
        raise ValueError('当前为只观察模式，请结束观察并按 README 完成相机适配和运动授权')
    target_id = request.get('track_id')
    if type(target_id) is not int or target_id < 0:
        raise ValueError('请先选定人物')
    state = json.loads((run/'status.json').read_text())
    # The command runner independently verifies depth, freshness, body state,
    # and motion ownership before it can send any nonzero command.
    if (state.get('controller') != 'op_follower_paper'
            or (state.get('target') or {}).get('id') != target_id
            or (state.get('target') or {}).get('state') != 'visible'):
        raise ValueError('请先选定画面中可见的人物')
    if not (state.get('measurement') or {}).get('valid') or time.monotonic()-state.get('capture_monotonic',0.)>.6:
        raise ValueError('等待选定人物的有效深度')
    if (run/'STOP').exists():
        raise ValueError('观察正在结束')
    stop = run/'STOP_TRIAL'
    stop.unlink(missing_ok=True)
    atomic(run/'trial_status.json', dict(state='starting', execute=True))
    with (run/'trial.log').open('ab') as log:
        proc = subprocess.Popen(
            [str(ROOT/'python/bin/python3'),'-E','-s','-B', str(ROOT/'run_follow_trial.py'),
             '--session', sid, '--target-id', str(target_id), '--paper', '--execute', '--seconds', '0',
             '--status-file', str(run/'trial_status.json'), '--stop-file', str(stop)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
        )
    (run/'trial.pid').write_text(str(proc.pid))

def control(body):
    runtime=ROOT/'runtime';runtime.mkdir(exist_ok=True)
    pointer=runtime/'trajectory_active.json';action=body['action']
    with (runtime/'trajectory_control.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:ref=json.loads(pointer.read_text())
        except (OSError,ValueError):ref={}
        active=alive(ref)
        if action=='start' and not active:
            if not json.loads((ROOT/'config/trajectory_observation.json').read_text()).get('camera_serial'):
                raise ValueError('请先运行 tools/setup_camera.py 配置 D435i 序列号')
            sid=uuid.uuid4().hex;run=runtime/('trajectory_'+sid);run.mkdir()
            with (run/'worker.log').open('wb') as log:
                env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
                proc=subprocess.Popen([str(ROOT/'python/bin/python3'),'-E','-s','-B',str(ROOT/'run_trajectory_observation.py'),
                    '--session',sid,'--seconds','0','--paper'],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
            ref=dict(session=sid,pid=proc.pid);atomic(pointer,ref);active=True
        if not ref:return dict(state='idle',alive=False,motion_enabled=False,message='启动观察后才加载组件'),b''
        sid=ref['session'];run=runtime/('trajectory_'+sid)
        if action in ('select','clear','stop','trial_start','trial_stop'):
            if body.get('session')!=sid:raise ValueError('观察会话已变化，请刷新后操作')
            if action=='stop':
                (run/'STOP_TRIAL').touch()
                (run/'STOP').touch()
                deadline=time.monotonic()+10
                while alive(ref) and time.monotonic()<deadline:time.sleep(.1)
                active=alive(ref)
            elif action == 'trial_stop':
                (run/'STOP_TRIAL').touch()
            elif action == 'trial_start':
                if not active:raise ValueError('观察未运行')
                start_trial(run,sid,body)
            else:
                if not active:raise ValueError('观察未运行')
                if trial_status(run)['active']:raise ValueError('请先停止跟随')
                if action=='select' and type(body.get('track_id')) is not int:raise ValueError('无效人物 ID')
                atomic(run/'command.json',dict(session=sid,id=uuid.uuid4().hex,action=action,track_id=body.get('track_id')))
        elif action not in ('status','start','preview'):raise ValueError('不支持的观察操作')
        try:state=json.loads((run/'status.json').read_text())
        except (OSError,ValueError):state=dict(session=sid,state='loading',tracks=[])
        trial = trial_status(run)
        state.update(alive=active,motion_trial=trial,motion_enabled=trial['active'],
                     age_s=max(0,time.monotonic()-state.get('updated',time.monotonic())))
        if not active and state.get('state')!='error':state['state']='stopped'
        if (run/'STOP').exists() and active:state.update(state='stopping',message='正在释放相机和模型')
        jpeg=b''
        if action=='preview' and active and state.get('state')=='observing':
            try:
                packet=(run/'preview.bin').read_bytes();n=struct.unpack('<I',packet[:4])[0]
                if n>len(packet)-4:raise ValueError('Truncated preview')
                state=json.loads(packet[4:4+n]);jpeg=packet[4+n:]
                state.update(age_s=max(0,time.monotonic()-state['capture_monotonic']),alive=active)
            except OSError:pass
        return state,jpeg

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--request');ap.add_argument('--pull',action='store_true');a=ap.parse_args()
    try:
        if a.pull:
            import sys
            # A request/response pipe, never a queued video stream. Idle pipe exits.
            while select.select([sys.stdin],[],[],12)[0]:
                line=sys.stdin.readline()
                if line.strip()!='next':break
                state,jpeg=control({'action':'preview'})
                raw=json.dumps(state,ensure_ascii=False,allow_nan=False).encode()
                packet=struct.pack('<I',len(raw))+raw+jpeg
                sys.stdout.buffer.write(struct.pack('<I',len(packet))+packet);sys.stdout.buffer.flush()
            return
        if not a.request:ap.error('--request or --pull required')
        body=json.loads(base64.b64decode(a.request));state,jpeg=control(body)
        raw=json.dumps(state,ensure_ascii=False,allow_nan=False).encode()
        if body['action']=='preview':
            import sys;sys.stdout.buffer.write(struct.pack('<I',len(raw))+raw+jpeg)
        else:print(raw.decode())
    except Exception as exc:
        import sys;print(str(exc),file=sys.stderr);raise SystemExit(1)
if __name__=='__main__':main()
