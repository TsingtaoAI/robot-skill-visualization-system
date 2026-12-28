"""Own one explicitly started yaw-only process; never starts with observation."""
import json
import os
from pathlib import Path
import subprocess
import time
import uuid
from .trial import TrialPolicy


class TurnOwner:
    def __init__(self, root):
        self.root = Path(root)
        self.process = self.log = self.output = self.stop_file = None
        self.mode='yaw'

    def status(self):
        active = bool(self.process and self.process.poll() is None)
        state = dict(state='starting' if active else 'idle')
        if self.output:
            try:
                state = json.loads(self.output.read_text())
            except (OSError, ValueError):
                pass
        if not active and state.get('state') != 'idle':
            state['state'] = 'stopped'
        state.update(active=active, yaw_only=self.mode=='yaw',mode=self.mode)
        if not active and self.process and self.process.returncode and not state.get('result'):
            state['result'] = '转向进程未能启动，请查看 turn.log'
        return state

    def start(self, state, mode='yaw'):
        if mode not in ('yaw','follow'):raise ValueError('未知跟随模式')
        if self.status()['active']:
            if self.mode==mode:return
            raise ValueError('请先停止当前运动，再切换跟随模式')
        if not state.get('alive') or state.get('source') != 'go2_front_onboard':
            raise ValueError('请先启动机载前相机观察')
        target = state.get('target') or {}
        if target.get('state') != 'visible':
            raise ValueError('请先选中当前可见的人物')
        try:
            TrialPolicy(state.get('session'), target.get('id')).command(state, time.monotonic())
        except ValueError as exc:
            raise ValueError('目标观测暂不可用，请稍后再开始转向') from exc
        if mode=='follow':
            if not (state.get('depth_status') or {}).get('enabled'):
                raise ValueError('连续跟随需要单目距离，请停止观察后勾选距离并重新启动')
            required=('config/front_yaw_model.json','config/continuous_follow.json','native/libopf_continuous.so',
                      'native/continuous_solver.json','read_front_lidar.py')
            if any(not (self.root/name).exists() for name in required):raise ValueError('机载连续跟随组件未部署完整')
        self.stop()
        self.mode=mode
        run = self.root/'runtime'/('turn_'+uuid.uuid4().hex)
        run.mkdir(parents=True)
        self.output, self.stop_file = run/'turn_status.json', run/'STOP'
        self.log = (run/'turn.log').open('wb')
        argv = ['/usr/bin/python3', str(self.root/'run_follow_trial.py'),
                '--session', state['session'], '--target-id', str(target['id']),
                '--seconds', '0', '--execute', '--status-file', str(self.output),
                '--stop-file', str(self.stop_file), '--owner-pid', str(os.getpid())]
        camera_model = self.root/'config/front_yaw_model.json'
        if camera_model.exists():
            argv.extend(['--yaw-model',str(camera_model)])
        if mode=='follow':
            argv.append('--continuous-follow')
            path_config=self.root/'config/path_follow.json'
            if path_config.exists() and json.loads(path_config.read_text()).get('enabled'):
                if any(not (self.root/name).exists() for name in ('run_nav2_follow.py','opfollower/path_owner.py')):
                    raise ValueError('路径跟随组件未部署完整')
                argv.append('--path-follow')
        try:
            self.process = subprocess.Popen(argv, cwd=self.root, stdin=subprocess.DEVNULL,
                stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        except BaseException:
            self.log.close(); self.log = None
            raise

    def stop(self):
        if self.process and self.process.poll() is None:
            self.stop_file.touch()
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                # Its finally block stops the existing motion gate. Never kill
                # the gate along with a process group before it can stop motion.
                self.process.wait(timeout=8)
        if self.log:
            self.log.close(); self.log = None
