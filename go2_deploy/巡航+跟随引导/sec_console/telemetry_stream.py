"""Read-only persistent navigation telemetry; never shares the lease channel.

One request in flight. There is no unsolicited push or queued snapshot backlog.
The remote worker measures age on Go2, and callers add the full local RTT.
"""
import json
import os
import selectors
import subprocess
import time
from .transport import python_command

MAX_FRAME = 2_000_000
OPEN_TIMEOUT = 8.0
READ_TIMEOUT = 2.0


def worker_code(root='/home/unitree/nav_thesis_sec/slam2d_ws/live_sessions'):
    return '''
import json,math,os,sys,time
from pathlib import Path
root=Path(ROOT).resolve()
for line in sys.stdin:
    request_id=None
    try:
        if len(line)>8192:raise ValueError('request too large')
        request=json.loads(line);request_id=request['request_id']
        session=Path(request['session']).resolve()
        if session.parent!=root:raise ValueError('invalid SEC session')
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        display=None
        try:
            source=session/'navigation_display.json'
            if source.resolve().parent!=session:raise ValueError('invalid display file')
            with source.open() as stream:
                raw=stream.read(64000)
                if stream.read(1):raise ValueError('display too large')
                packet=json.loads(raw)
            age=time.time()-packet['wall_time']
            if not math.isfinite(age) or age<0:raise ValueError('invalid display age')
            if packet.get('session_id')!=session.name or packet.get('boot_id')!=boot_id:
                raise ValueError('display identity mismatch')
            display=dict(packet=packet,age_s=age)
        except Exception:pass
        if request.get('display_only'):
            output=dict(request_id=request_id,result=dict(display=display,boot_id=boot_id))
            print(json.dumps(output,separators=(',',':')),flush=True)
            continue
        source=session/'navigation_status.json'
        if source.resolve().parent!=session:raise ValueError('invalid status file')
        with source.open() as stream:
            raw=stream.read(1900000)
            if stream.read(1):raise ValueError('status too large')
            snapshot=json.loads(raw)
            age=time.time()-os.fstat(stream.fileno()).st_mtime
        if snapshot.get('session_id')!=session.name:raise ValueError('session identity mismatch')
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        output=dict(request_id=request_id,result=dict(snapshot=snapshot,age_s=age,boot_id=boot_id,display=display))
    except Exception as exc:
        output=dict(request_id=request_id,error=str(exc))
    print(json.dumps(output,separators=(',',':')),flush=True)
'''.replace('ROOT',repr(root),1)


class TelemetryReader:
    def __init__(self, host, code=None):
        self.host=host
        self.code=worker_code() if code is None else code
        self.process=None
        self.sequence=0

    def close(self):
        process,self.process=self.process,None
        if process is None:return
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=.3)
            except subprocess.TimeoutExpired:
                process.kill();process.wait(timeout=.3)
        for stream in (process.stdin,process.stdout):
            if stream:stream.close()

    def _open(self):
        self.close()
        self.process=subprocess.Popen([
            'ssh','-C','-T','-S','none','-o','ControlMaster=no',
            '-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
            '-o','ConnectTimeout=4','-o','ServerAliveInterval=2',
            '-o','ServerAliveCountMax=2',self.host,python_command(self.code)],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,bufsize=0)
        os.set_blocking(self.process.stdin.fileno(),False)
        os.set_blocking(self.process.stdout.fileno(),False)

    def read(self, session, timeout=None, *, display_only=False):
        try:
            opening=self.process is None or self.process.poll() is not None
            if opening:self._open()
            process=self.process
            # Authentication/reconnection may take longer than a live read.
            # Callers still add the entire elapsed time to source age.
            deadline=time.monotonic()+(timeout if timeout is not None else (OPEN_TIMEOUT if opening else READ_TIMEOUT))
            self.sequence+=1
            sequence=self.sequence
            payload=json.dumps(dict(request_id=sequence,session=str(session),display_only=display_only)).encode()+b'\n'
            if len(payload)>8192:raise ValueError('Telemetry request too large')
            received=bytearray()
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdin,selectors.EVENT_WRITE)
                selector.register(process.stdout,selectors.EVENT_READ)
                while True:
                    remaining=deadline-time.monotonic()
                    if remaining<=0:raise TimeoutError('导航状态连接响应超时')
                    for key,_ in selector.select(remaining):
                        if key.fileobj is process.stdin:
                            try:written=os.write(key.fd,payload)
                            except BlockingIOError:continue
                            payload=payload[written:]
                            if not payload:selector.unregister(key.fileobj)
                        else:
                            try:block=os.read(key.fd,65536)
                            except BlockingIOError:continue
                            if not block:raise ConnectionError('导航状态连接已断开')
                            received.extend(block)
                            if len(received)>MAX_FRAME:raise ValueError('Telemetry response too large')
                            if b'\n' in received:
                                row,extra=received.split(b'\n',1)
                                result=json.loads(row)
                                if extra or result.get('request_id')!=sequence:
                                    raise ValueError('Telemetry response sequence mismatch')
                                if result.get('error'):raise RuntimeError(result['error'])
                                value=result['result']
                                if not display_only and value['snapshot'].get('session_id')!=os.path.basename(str(session)):
                                    raise ValueError('Telemetry session identity mismatch')
                                return value
        except Exception:
            self.close()
            raise


def poll_delay(started, finished, failed=False, interval=.2):
    """No extra 200 ms after each read; no catch-up burst after a slow read."""
    return max(.5 if failed else .02,(1. if failed else interval)-max(0.,finished-started))
