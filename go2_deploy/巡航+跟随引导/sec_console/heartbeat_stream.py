"""Dedicated SSH JSON-lines transport for leases only; no motion interfaces.

One in-flight request, bounded I/O, no replay queue. On any timeout the channel
is discarded. The relay must probe a new channel before sending a deadline.
"""
import json
import os
import selectors
import subprocess
import time
from .transport import python_command


class LeaseStream:
    def __init__(self, host, worker_code):
        self.host = host
        self.worker_code = worker_code
        self.process = None
        self.sequence = 0
        self.pending = []
        self.received = bytearray()

    @property
    def connected(self):
        return self.process is not None and self.process.poll() is None

    def close(self):
        self.pending.clear()
        self.received.clear()
        process, self.process = self.process, None
        if process is None:
            return
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=.3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=.3)
        for stream in (process.stdin, process.stdout):
            if stream:
                stream.close()

    def _open(self):
        self.close()
        # A separate TCP connection avoids sharing a congested telemetry stream.
        self.process = subprocess.Popen([
            'ssh', '-T', '-S', 'none', '-o', 'ControlMaster=no',
            '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
            '-o', 'ConnectTimeout=4', '-o', 'ServerAliveInterval=2',
            '-o', 'ServerAliveCountMax=2', self.host,
            python_command(self.worker_code),
        ], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, bufsize=0)
        os.set_blocking(self.process.stdin.fileno(), False)
        os.set_blocking(self.process.stdout.fileno(), False)

    def request(self, args, timeout=1.0):
        try:
            if not self.connected:
                self._open()
            self.sequence += 1
            request_id = self.sequence
            payload = json.dumps(dict(request_id=request_id, args=args)).encode() + b'\n'
            if len(payload) > 8192:
                raise ValueError('Heartbeat request too large')
            deadline = time.monotonic() + timeout
            received = bytearray()
            with selectors.DefaultSelector() as selector:
                selector.register(self.process.stdin, selectors.EVENT_WRITE)
                selector.register(self.process.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError('Go2 心跳专用连接响应超时')
                    events = selector.select(remaining)
                    for key, _ in events:
                        if key.fileobj is self.process.stdin:
                            try:
                                written = os.write(key.fd, payload)
                            except BlockingIOError:
                                continue
                            payload = payload[written:]
                            if not payload:
                                selector.unregister(key.fileobj)
                        else:
                            try:
                                block = os.read(key.fd, 8192)
                            except BlockingIOError:
                                continue
                            if not block:
                                raise ConnectionError('Go2 心跳专用连接已断开')
                            received.extend(block)
                            if len(received) > 65536:
                                raise ValueError('Heartbeat response too large')
                            if b'\n' in received:
                                row, extra = received.split(b'\n', 1)
                                result = json.loads(row)
                                if extra or result.get('request_id') != request_id:
                                    raise ValueError('Heartbeat response sequence mismatch')
                                if result.get('error'):
                                    raise RuntimeError('Go2 心跳接收端拒绝请求: ' + result['error'])
                                return result['result']
        except Exception:
            self.close()
            raise

    def submit(self, args):
        """Bounded nonblocking pipeline: do not wait for the previous reply.

        Every packet carries its original absolute expiry. At most eight small
        packets can be outstanding; callers coalesce to their latest receipt.
        """
        if len(self.pending) >= 8:
            return None
        try:
            if not self.connected:
                self._open()
            self.sequence += 1
            request_id = self.sequence
            payload = json.dumps(dict(request_id=request_id, args=args)).encode()+b'\n'
            if len(payload) > 8192:
                raise ValueError('Heartbeat request too large')
            deadline = time.monotonic()+.02
            with selectors.DefaultSelector() as selector:
                selector.register(self.process.stdin, selectors.EVENT_WRITE)
                while payload:
                    left = deadline-time.monotonic()
                    if left <= 0 or not selector.select(left):
                        raise TimeoutError('Heartbeat sender backpressure')
                    try:
                        count = os.write(self.process.stdin.fileno(), payload)
                    except BlockingIOError:
                        continue
                    payload = payload[count:]
            self.pending.append(request_id)
            return request_id
        except Exception:
            self.close()
            raise

    def collect(self):
        """Drain available acknowledgements without blocking new observations."""
        try:
            if not self.connected:
                if self.pending:
                    raise ConnectionError('Heartbeat worker exited')
                return []
            while True:
                try:
                    block = os.read(self.process.stdout.fileno(), 8192)
                except BlockingIOError:
                    break
                if not block:
                    raise ConnectionError('Heartbeat channel closed')
                self.received.extend(block)
                if len(self.received)>65536:
                    raise ValueError('Heartbeat response too large')
            replies=[]
            while b'\n' in self.received:
                row, rest=self.received.split(b'\n',1)
                self.received=bytearray(rest)
                value=json.loads(row)
                if not self.pending or value.get('request_id')!=self.pending[0]:
                    raise ValueError('Heartbeat response sequence mismatch')
                self.pending.pop(0)
                if value.get('error'):
                    raise RuntimeError('Heartbeat worker rejected request')
                replies.append(value)
            return replies
        except Exception:
            self.close()
            raise
