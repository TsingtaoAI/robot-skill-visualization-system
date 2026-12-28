"""Local camera/tracking owner. Unix socket for preview and one-time approval.

Capturing never waits for workstation pulls. No robot SDK, cmd_vel or Nav2
client is imported. The navigation owner consumes the local evidence file.
"""
import argparse
import copy
import fcntl
import json
import os
import signal
import socketserver
import struct
import threading
import time
from pathlib import Path
from .transport import CameraTransport
from .onboard_tracking import OnboardTracker


def atomic(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, allow_nan=False))
    temp.replace(path)


class CameraOwner:
    def __init__(self, root, serial):
        self.root, self.serial = root, serial
        self.cv = threading.Condition(threading.RLock())
        self.thread = None
        self.stopping = threading.Event()
        self.tracker = OnboardTracker()
        self.packet = None
        self.error = ''
        self.last_client = time.monotonic()
        self.released = False
        self._publish()

    def _publish(self):
        value = self.tracker.evidence(time.monotonic())
        value.update(camera_active=bool(self.thread and self.thread.is_alive() and not self.stopping.is_set()),
                     error=self.error)
        atomic(self.root/'guest_evidence.json', value)
        return value

    def start(self):
        with self.cv:
            self.last_client = time.monotonic()
            if self.thread and self.thread.is_alive():
                if self.stopping.is_set():raise RuntimeError('相机正在释放，请稍后重连')
                return self.tracker.session
            self.tracker = OnboardTracker();self.packet=None;self.error='';self.released=False
            self.stopping.clear()
            self.thread = threading.Thread(target=self._capture, daemon=True)
            self.thread.start()
            return self.tracker.session

    def stop(self, session=None):
        with self.cv:
            if session is not None and session != self.tracker.session:return False
            self.released = True
            self.tracker.revoke();self.stopping.set();self._publish();self.cv.notify_all()
        if self.thread:self.thread.join(timeout=7.)
        return True

    def navigation_owns(self):
        # A single local pointer is written only by the Nav2 mission owner.
        try:
            ref=json.loads((self.root/'guidance_owner.json').read_text())
            return (ref.get('session') == self.tracker.session and
                    0 <= time.monotonic()-ref.get('updated',0) < 2.)
        except (OSError,ValueError):return False

    def _capture(self):
        transport = CameraTransport(None,str(self.root),self.serial,local=True)
        # Optional rear appearance features are used for short reacquisition,
        # never as a repeated gate on an uninterrupted box track.
        engine=self.root/'models/osnet_fp16.engine'
        if engine.exists():transport.argv.append(str(engine))
        try:
            transport.start();previous=-1
            while not self.stopping.is_set():
                began=time.monotonic()
                if began-self.last_client > 20. and not self.navigation_owns():break
                meta,jpeg,elapsed=transport.pull(startup=previous<0)
                captured=meta.get('request_monotonic',began)
                if not isinstance(captured,(float,int)) or not 0 <= time.monotonic()-captured < 5:
                    raise ValueError('机载相机时间戳无效')
                with self.cv:
                    if self.stopping.is_set():break
                    boxes,guest=self.tracker.update(meta['detections'],meta['source_frame'],captured,time.monotonic())
                    previous=meta['source_frame']
                    meta=dict(meta,detections=boxes,onboard_guest=guest)
                    self.packet=(meta,jpeg,captured)
                    self._publish();self.cv.notify_all()
                self.stopping.wait(max(0.,.125-(time.monotonic()-began)))
        except Exception as exc:
            with self.cv:self.error=str(exc)[-160:]
        finally:
            transport.close()
            with self.cv:
                self.tracker.revoke();self.stopping.set();self._publish();self.cv.notify_all()

    def request(self, body):
        action=body.get('action')
        if action == 'start':return dict(session=self.start()),b''
        if action == 'stop':return dict(stopped=self.stop(body.get('session'))),b''
        requested=time.monotonic()
        with self.cv:
            if body.get('session') != self.tracker.session:raise ValueError('相机观察会话已变化')
            if action != 'frame':raise ValueError('unsupported observation request')
            self.last_client=requested
            approval=body.get('approval')
            if approval:
                self.tracker.approve(self.tracker.session,approval.get('track'),approval.get('target_key'),requested)
            until=requested+(15. if self.packet is None else 5.)
            while (self.packet is None or self.packet[0]['source_frame'] <= body.get('after',-1)) and not self.stopping.is_set():
                left=until-time.monotonic()
                if left<=0:raise TimeoutError('机载相机没有新画面')
                self.cv.wait(left)
            if self.stopping.is_set():raise RuntimeError(self.error or '机载相机已停止')
            meta,jpeg,captured=self.packet
            result=copy.deepcopy(meta)
            # Preserve age of a frame acquired before this preview request.
            result['request_monotonic']=requested
            result['buffer_age_s']=max(0.,requested-captured)
            result['onboard_guest']=self.tracker.evidence(time.monotonic())
            for d in result['detections']:d.pop('embedding',None)
            return result,jpeg


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runtime',required=True)
    ap.add_argument('--serial',required=True);args=ap.parse_args()
    os.umask(0o077)
    root=Path(args.runtime).resolve()
    lock=(root/'observer.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    owner=CameraOwner(root,args.serial)
    path=root/'observer.sock';path.unlink(missing_ok=True)
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(20.)
            try:
                body=json.loads(self.rfile.readline(8192))
                meta,jpeg=owner.request(body)
            except Exception as exc:meta,jpeg=dict(error=str(exc)[-160:]),b''
            raw=json.dumps(meta,allow_nan=False).encode()
            self.wfile.write(struct.pack('<II',len(raw),len(jpeg))+raw+jpeg)
    class Server(socketserver.ThreadingUnixStreamServer):
        daemon_threads=True
    server=Server(str(path),Handler)
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:server.serve_forever(poll_interval=.1)
    except KeyboardInterrupt:pass
    finally:owner.stop();server.server_close();path.unlink(missing_ok=True);lock.close()


if __name__=='__main__':main()
