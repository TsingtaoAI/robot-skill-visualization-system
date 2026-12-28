"""Workstation turn lease; no SDK motion client on this side."""
import json
import os
import select
import subprocess
import time
from sec_console.motion_preflight import ENV, PROBE, validate_motion_state
from sec_console.transport import python_command
from .destinations import Destinations
from .turn import checked_rate


class TurnTransport:
    def __init__(self, host, token):
        self.settings = Destinations(token)
        self.ssh = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
                    '-o', 'ServerAliveInterval=2', '-o', 'ServerAliveCountMax=2', host]

    def run(self, valid, progress):
        if not valid(): raise ValueError('转身任务已取消')
        rate = checked_rate(self.settings.get('/api/navigation/settings').get('angular_rps'))
        check = subprocess.run(self.ssh+[ENV+python_command(PROBE)], capture_output=True, text=True, timeout=14)
        rows = [s.split('=',1)[1] for s in check.stdout.splitlines() if s.startswith('SEC_MOTION_STATE=')]
        validate_motion_state(json.loads(rows[-1]) if check.returncode == 0 and rows else {})
        if not valid(): raise ValueError('转身任务已取消或页面失联')
        command = ENV+'cd /home/unitree/nav_thesis_sec/slam2d_ws && exec python3 -B -m sec_follow.turn --angular-rps '+str(rate)
        process = subprocess.Popen(self.ssh+[command], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        os.set_blocking(process.stdin.fileno(), False)
        started = last = time.monotonic(); buffer = b''; result = None
        try:
            while time.monotonic()-started < 40:
                if not valid(): raise ValueError('转身任务取消或工作台失联')
                try: os.write(process.stdin.fileno(), b'lease\n')
                except (OSError, BlockingIOError): raise ValueError('转身通信中断')
                if select.select([process.stdout], [], [], .15)[0]:
                    chunk = os.read(process.stdout.fileno(), 4096)
                    if not chunk: break
                    buffer += chunk
                    if len(buffer) > 8192: raise ValueError('转身反馈格式错误')
                    while b'\n' in buffer:
                        line, buffer = buffer.split(b'\n', 1)
                        value = json.loads(line)
                        last = time.monotonic(); progress(value)
                        if value.get('state') in ('done','failed'): result = value
                    if result: break
                if time.monotonic()-last > 12: raise ValueError('转身反馈超时')
            if not result or result.get('state') != 'done':
                raise ValueError((result or {}).get('message') or '转身未完成')
        finally:
            process.stdin.close()  # EOF revokes robot-local lease.
            try: process.wait(timeout=5)
            except subprocess.TimeoutExpired: process.terminate(); process.wait(timeout=3)
            process.stdout.close()
