"""Explicit front-camera observation adapter; shares the existing camera service.

Construction does not start HTTP, SSH, capture or inference. No robot motion API.
The returned elapsed value includes camera age, HTTP transit and inference RTT,
so PersonService applies its existing end-to-end freshness gate unchanged.
"""
import io
import json
import math
import os
import select
import shlex
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.request

from .transport import CameraTransport

MAX_JPEG = 1_000_000
MAX_META = 32768
MAX_AGE = 1.5


class FrontFrameUnavailable(TimeoutError):
    """Discard this frame. No incomplete detector request is in the pipe."""


def image_shape(jpeg):
    from PIL import Image
    if not 100 <= len(jpeg) <= MAX_JPEG or not jpeg.startswith(b'\xff\xd8') or not jpeg.endswith(b'\xff\xd9'):
        raise ValueError('前相机 JPEG 格式或大小无效')
    with Image.open(io.BytesIO(jpeg)) as image:
        width, height = image.size
        if image.format != 'JPEG' or not 160 <= width <= 1920 or not 120 <= height <= 1080:
            raise ValueError('前相机尺寸不受支持')
        return width, height


def camera_age(headers, rtt):
    try:
        age = float(headers['X-SEC-Frame-Age-Ms']) / 1000
        wait = float(headers['X-SEC-Frame-Wait-Ms']) / 1000
    except (KeyError, TypeError, ValueError):
        raise ValueError('前相机缺少有效时效信息')
    if not all(math.isfinite(v) and v >= 0 for v in (age, wait, rtt)) or wait > rtt + .02:
        raise ValueError('前相机时效信息无效')
    return age + max(0., rtt - wait)


class FrontCameraTransport(CameraTransport):
    def __init__(self, host, remote, token, camera_url='http://127.0.0.1:8903',
                 opener=urllib.request.urlopen, clock=time.monotonic):
        # The detector endpoint receives images, never acquires a second camera.
        self.argv = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
                     '-o', 'ServerAliveInterval=3', '-o', 'ServerAliveCountMax=2', host,
                     'exec ' + ' '.join(shlex.quote(str(x)) for x in
                     [remote + '/image_worker', remote + '/models/yolo26n_fp16.engine',
                      remote + '/front_inference.lock'])]
        self.token, self.camera_url = token, camera_url.rstrip('/')
        self.opener, self.clock = opener, clock
        self.process = None
        self.stderr_thread = None
        self.last_error = ''
        self.after = -1
        self.request_id = 0

    def start(self):
        if self.process is not None:
            raise RuntimeError('前相机推理已经启动')
        self.process = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, bufsize=0)
        os.set_blocking(self.process.stdin.fileno(), False)
        self.stderr_thread = threading.Thread(target=self._stderr, args=(self.process,), daemon=True)
        self.stderr_thread.start()
        # Warm-up precedes requesting any camera frame, so cold CUDA/TensorRT
        # startup cannot age the first observation or masquerade as low FPS.
        if self._read(4, time.monotonic()+12) != b'R26\n':
            raise ValueError('前视推理程序版本或就绪协议不匹配')

    def _stderr(self, process):
        try:
            super()._stderr(process)
        except (OSError, ValueError):
            pass

    def _camera_frame(self):
        began = self.clock()
        request = urllib.request.Request(self.camera_url + '/frame?after=' + str(self.after),
                                         headers={'X-SEC-Token': self.token})
        with self.opener(request, timeout=1.5) as response:
            if response.status == 204:
                raise TimeoutError('前相机尚无新鲜画面')
            if response.status != 200:
                raise RuntimeError('前相机服务没有返回画面')
            try:
                size = int(response.headers['Content-Length'])
                sequence = int(response.headers['X-SEC-Frame-Id'])
            except (KeyError, TypeError, ValueError):
                raise ValueError('前相机帧信息无效')
            if not 100 <= size <= MAX_JPEG or not 0 <= sequence < 2**53 or sequence <= self.after:
                raise ValueError('前相机画面大小异常或编号没有前进')
            raw = bytearray()
            # read1 performs one bounded underlying read instead of accumulating
            # an indefinitely trickled Content-Length inside HTTPResponse.read.
            while len(raw) < size:
                if self.clock() - began >= 1.5:
                    raise TimeoutError('前相机画面传输超时')
                chunk = response.read1(min(65536, size - len(raw)))
                if not chunk:
                    raise EOFError('前相机画面不完整')
                raw.extend(chunk)
            received = self.clock()
            age = camera_age(response.headers, received - began)
        jpeg = bytes(raw)
        image_shape(jpeg)
        age += max(0., self.clock() - received)
        if age >= MAX_AGE:
            raise TimeoutError('前相机画面已过期')
        self.after = sequence
        return sequence, jpeg, age

    def _write(self, payload, deadline):
        sent = 0
        stream = self.process.stdin
        while sent < len(payload):
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([], [stream], [], left)[1]:
                raise TimeoutError('前相机推理输入超时')
            try:
                n = os.write(stream.fileno(), memoryview(payload)[sent:])
            except BlockingIOError:
                continue
            if n <= 0:
                raise EOFError('前相机推理输入已关闭')
            sent += n

    def pull(self, startup=False):
        if self.process is None:
            raise RuntimeError('前相机推理未启动')
        deadline = time.monotonic() + (12 if startup else 2)
        while True:
            try:
                sequence, jpeg, age = self._camera_frame()
                break
            except (TimeoutError, EOFError) as exc:
                # The shared camera is on-demand: its first HTTP request may
                # legitimately be 204 while capture starts. Never emit a frame
                # until a real, fresh source arrives within this startup budget.
                if not startup or time.monotonic() >= deadline:
                    raise FrontFrameUnavailable(str(exc)) from exc
                time.sleep(.05)
        began = time.monotonic()
        # The HTTP wait is already accounted for by camera_age(). A partial
        # detector packet still requires a real reconnect to restore framing.
        deadline = began + 2.
        self.request_id += 1
        if self.request_id >= 2**32:
            raise ValueError('前相机请求编号达到上限')
        # A blocked SSH pipe never consumes the full process-start deadline.
        self._write(struct.pack('<II', self.request_id, len(jpeg)) + jpeg, min(deadline, began + 1))
        a, b = struct.unpack('<II', self._read(8, deadline))
        if not 1 <= a <= MAX_META or not 100 <= b <= MAX_JPEG:
            raise ValueError('前相机推理结果大小异常')
        meta = json.loads(self._read(a, deadline))
        image = self._read(b, deadline)
        from .service import validate_packet
        validate_packet(meta, image)
        if (type(meta.get('request_id')) is not int or meta['request_id'] != self.request_id
                or meta.get('source') != 'front_native'
                or meta.get('depth_available') is not False or meta.get('bearing_calibrated') is not False
                or any(d.get('distance_m') is not None or d.get('bearing_deg') != 0 for d in meta['detections'])):
            raise ValueError('前相机推理来源或深度语义不匹配')
        if image_shape(image) != (640, 480):
            raise ValueError('前相机推理图像尺寸不匹配')
        elapsed = age + time.monotonic() - began
        if elapsed >= MAX_AGE:
            raise FrontFrameUnavailable('前相机识别结果已过期')
        meta = dict(meta, source_frame=sequence, observation_age_ms=round(elapsed * 1000, 1))
        return meta, image, elapsed

    def close(self):
        try:
            super().close()
        finally:
            if self.stderr_thread:
                self.stderr_thread.join(timeout=1)
            self.process = None
