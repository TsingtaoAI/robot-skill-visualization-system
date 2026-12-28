"""Bounded pull protocol to a camera/inference worker; no motion transport."""
import json
import select
import shlex
import struct
import subprocess
import threading
import time
from .camera_age import CameraAge


class CameraTransport:
    def __init__(self, host, remote, serial, *, local=False, onboard=False):
        self.onboard = onboard
        self.local = local
        self.approval = None
        self.approved_key = None
        worker = [remote + '/worker', remote + '/models/yolo26n_fp16.engine', serial,
                  remote + '/camera.lock']
        if onboard:
            worker = ['python3', remote+'/onboard_code/sec_person/onboard_client.py',
                      '--socket', remote+'/observer.sock']
        # Opt-in direct child process when this service is deployed onboard.
        # Same packet framing, timeout and camera lock; no SSH loopback required.
        self.argv = worker if local else ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
                     '-o', 'ServerAliveInterval=3', '-o', 'ServerAliveCountMax=2', host,
                     'exec ' + ' '.join(shlex.quote(str(x)) for x in worker)]
        self.process = None
        self.last_error = ''

    def start(self):
        self.camera_age = CameraAge()
        self.process = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, bufsize=0)
        threading.Thread(target=self._stderr, args=(self.process,), daemon=True).start()

    def _stderr(self, process):
        for line in iter(lambda: process.stderr.readline(512), b''):
            self.last_error = line.decode(errors='replace').strip()[-300:]

    def _read(self, size, deadline):
        result = bytearray()
        while len(result) < size:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([self.process.stdout], [], [], max(0, left))[0]:
                raise TimeoutError('相机取流超时')
            chunk = self.process.stdout.read(min(size - len(result), 65536))
            if not chunk:
                raise RuntimeError(self.last_error or '相机进程已退出')
            result.extend(chunk)
        return bytes(result)

    def pull(self, startup=False):
        began = time.monotonic()
        request = (json.dumps(dict(action='frame', approval=self.approval)).encode()+b'\n'
                   if self.onboard else b'next\n')
        self.process.stdin.write(request)
        self.approval = None
        self.process.stdin.flush()
        deadline = began + (15 if startup else 5)
        a, b = struct.unpack('<II', self._read(8, deadline))
        if not 1 <= a <= (131072 if self.local else 32768) or not 100 <= b <= 1_000_000:
            raise ValueError('相机数据包大小异常')
        meta = json.loads(self._read(a, deadline))
        jpeg = self._read(b, deadline)
        received = time.monotonic()
        elapsed = received - began
        # Overwrite any wire value: only this local transport computes the bound.
        meta['_observation_age_s'] = self.camera_age.bound(began, received, meta.get('request_monotonic'))
        if self.onboard:
            guest=meta.get('onboard_guest') or {}
            self.approved_key=(guest.get('session'),guest.get('approved_track'),tuple(guest.get('target_key') or []))
            age=meta.get('buffer_age_s',0.)
            if type(age) not in (float,int) or not 0 <= age <= 5.:raise ValueError('机载缓存时间无效')
            meta['_observation_age_s'] += age
        meta['transport_round_trip_ms'] = round(elapsed*1000, 2)
        return meta, jpeg, elapsed

    def approve(self, frame, detection_id, target_key):
        if not self.onboard:return
        guest=frame.get('onboard_guest') or {}
        d=next((d for d in frame['detections'] if d['id']==detection_id),None)
        if not d or not d.get('track_token'):return
        key=(guest.get('session'),d['track_token'],tuple(target_key))
        if key!=self.approved_key:
            self.approval=dict(track=d['track_token'],target_key=list(target_key))

    def release(self):
        if self.onboard and self.process and self.process.poll() is None:
            try:self.process.stdin.write(b'{"action":"stop"}\n');self.process.stdin.flush()
            except (OSError,BrokenPipeError):pass

    def close(self):
        p = self.process
        if p is None:
            return
        # Closing SSH stdin allows remote worker to exit and release D435i.
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill(); p.wait(timeout=2)
        for stream in (p.stdout, p.stderr):
            stream.close()
