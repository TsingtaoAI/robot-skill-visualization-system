"""One bounded 180-degree experiment, through the existing nav_gate only.

Robot-local yaw is integrated in radians, never AMCL map heading. No forward
command, mode switch, stand-up, navigation restart or unattended retry.
"""
import math
from sec_slam2d.nav_config import SPEED_LIMITS, DEFAULT_SPEEDS


def checked_rate(rate):
    if (type(rate) not in (int, float) or not math.isfinite(rate)
            or not SPEED_LIMITS['angular_rps'][0] <= rate <= SPEED_LIMITS['angular_rps'][1]):
        raise ValueError('导航转向速度配置无效')
    return float(rate)


class TurnProgress:
    def __init__(self, rate=DEFAULT_SPEEDS['angular_rps']):
        self.rate = checked_rate(rate)
        self.previous = None
        self.start_position = None
        self.total = 0.

    def step(self, body):
        sport = body.get('sport') or {}
        yaw = (sport.get('rpy') or [None]*3)[2]
        position = sport.get('position') or []
        if (type(yaw) not in (int, float) or not math.isfinite(yaw)
                or len(position) < 2 or not all(math.isfinite(v) for v in position[:2])):
            raise ValueError('转身姿态数据无效')
        if self.previous is None:
            self.start_position = position[:2]
        else:
            delta = math.atan2(math.sin(yaw-self.previous), math.cos(yaw-self.previous))
            if abs(delta) > .3:
                raise ValueError('转身角度反馈跳变')
            self.total += delta
        self.previous = yaw
        if math.hypot(*(a-b for a,b in zip(position[:2], self.start_position))) > .30:
            raise ValueError('原地转身位移超过 30 厘米')
        if self.total < -.15 or self.total > math.pi+.15:
            raise ValueError('实际转向或角度超出范围')
        remaining = math.pi-self.total
        return 0. if remaining < .06 else min(self.rate, max(SPEED_LIMITS['angular_rps'][0], remaining*1.5))


def main(root=None, angular_rps=DEFAULT_SPEEDS['angular_rps']):
    import json, os, signal, subprocess, sys, threading, time, uuid
    from pathlib import Path
    from sec_slam2d.live_map import atomic
    angular_rps = checked_rate(angular_rps)
    root = root or Path('/home/unitree/nav_thesis_sec/slam2d_ws/live_sessions') / ('escort_turn_'+uuid.uuid4().hex)
    root.mkdir(mode=0o700, parents=True)
    lease = [time.monotonic(), True]
    def reader():
        try:
            for line in sys.stdin:
                if line.strip() != 'lease': break
                lease[0] = time.monotonic()
        finally:
            lease[1] = False
    threading.Thread(target=reader, daemon=True).start()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: lease.__setitem__(1, False))
    def report(**value):
        print(json.dumps(value, ensure_ascii=False), flush=True)
    gate = None
    try:
        # nav_gate owns the same live_sessions/motion.lock as navigation. If
        # occupied it exits; never stop or replace another owner's process.
        with (root/'gate.log').open('w') as log:
            gate = subprocess.Popen([sys.executable, '-B', '-m', 'sec_slam2d.nav_gate', '--session', str(root)], stdout=log, stderr=log)
        started = time.monotonic(); moving = None; last_stamp = None; last_body = started
        progress = TurnProgress(angular_rps); settled = None; progress_at = None; progress_angle = 0.
        while True:
            now = time.monotonic()
            if not lease[1] or now-lease[0] > .6:
                raise ValueError('转身通信许可中断')
            if gate.poll() is not None:
                raise ValueError('运动入口被占用或守护进程退出；未接管导航')
            try: body = json.loads((root/'body.json').read_text())
            except (OSError, ValueError): body = {}
            # Compare timestamps only for change. No cross-host clock arithmetic.
            stamp = body.get('wall_time')
            if stamp is not None and stamp != last_stamp:
                last_stamp, last_body = stamp, now
                if not body.get('ready'):
                    if moving is not None:
                        raise ValueError(body.get('inhibit') or '机身不满足运动条件')
                else:
                    if body.get('blocked_runs') and settled is None:
                        raise ValueError((body.get('last_stop') or {}).get('reason') or '运动已被守护停止')
                    if moving is None:
                        velocity = body['sport'].get('velocity', [9,9,9])
                        if max(abs(v) for v in velocity) > .05:
                            raise ValueError('机身尚未停稳')
                        moving = now
                    speed = progress.step(body)
                    if progress_at is None or progress.total-progress_angle >= .05:
                        progress_at, progress_angle = now, progress.total
                    if settled is None and speed and now-progress_at > 3:
                        raise ValueError('持续 3 秒没有有效转身进展，已停车')
                    if speed == 0:
                        settled = settled or now
                        atomic(root/'drive.json', dict(kind='stop', monotonic=now))
                        if (now-settled >= .8 and abs(body['sport'].get('yaw_speed', 9)) < .06
                                and max(abs(v) for v in body['sport'].get('velocity', [9,9,9])) < .05):
                            report(state='done', degrees=round(math.degrees(progress.total),1), session=str(root))
                            return
                    elif settled is None:
                        atomic(root/'drive.json', dict(kind='move', run_id=root.name,
                               velocity=[0.,0.,speed], monotonic=now))
                    report(state='turning' if settled is None else 'settling', degrees=round(math.degrees(progress.total),1), angular_rps=angular_rps)
            # Commands refreshed between 5 Hz body updates, but only while the
            # locally observed body stream is fresh and before settling.
            if moving is not None and settled is None and now-last_body < .35:
                atomic(root/'drive.json', dict(kind='move', run_id=root.name,
                       velocity=[0.,0.,speed], monotonic=now))
            if moving is not None and (now-last_body > .5 or now-moving > 25):
                raise ValueError('转身反馈中断或超时')
            if moving is None and now-started > 9:
                raise ValueError(body.get('inhibit') or '等待实时机身状态超时')
            time.sleep(.05)
    except Exception as exc:
        report(state='failed', message=str(exc), session=str(root))
    finally:
        atomic(root/'drive.json', dict(kind='stop', monotonic=time.monotonic()))
        (root/'STOP_GATE').touch()
        if gate is not None:
            try: gate.wait(timeout=3)
            except subprocess.TimeoutExpired:
                gate.terminate()
                try: gate.wait(timeout=2)
                except subprocess.TimeoutExpired: gate.kill(); gate.wait()


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--angular-rps',type=float,required=True)
    main(angular_rps=parser.parse_args().angular_rps)
