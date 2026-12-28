"""Independent SEC camera preview service. No map/navigation imports or motion commands.

One on-demand SSH sampler, one latest-frame slot. Slow viewers skip frames.
Closing/collapsing all viewers releases the camera after 8 seconds.
"""

from .camera_http import make_handler
from .camera_capture import backend_settings

from sec_common.lifecycle import WorkerGroup

from sec_common.config import load_config
import argparse, collections, fcntl, json, logging, math, secrets, shlex, signal, socket, struct, subprocess, threading, time
from logging.handlers import RotatingFileHandler
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs


class Camera:
    def __init__(self, config, *, autostart=True, diagnostic_logger=None):
        self.backend,self.interface=backend_settings(config.get('camera'))
        self.age_origin=('sdk_receipt' if self.backend=='sdk_snapshot' else 'gst_receiver_running_time')
        self.diagnostic_logger = diagnostic_logger
        self.host = config["robot"]["ssh_host"]
        self.remote = (
            config["robot"]["remote_root"].rstrip("/") + "/sec_camera/capture.py"
        )
        self.cv = threading.Condition()
        self.jpeg = None
        self.seq = 0
        self.received = 0.0
        self.source_age = 0.0
        self.width = 640
        self.quality = 55
        self.photo_until = 0.0
        self.ticks = collections.deque(maxlen=100)
        self.demand = 0.0
        self.proc = None
        self.error = "等待打开相机"
        self.closed = threading.Event()
        self._workers = WorkerGroup(
            self.closed,
            [
                ("sec-camera-capture", self.worker),
                ("sec-camera-watchdog", self.watchdog),
            ],
        )
        if autostart:
            self.start_workers()

    def start_workers(self):
        self._workers.start()

    def diagnostic(self, event, **fields):
        if self.diagnostic_logger is not None:
            self.diagnostic_logger.info(json.dumps(dict(wall_time=time.time(),event=event,**fields),ensure_ascii=False))

    def drain_stderr(self, proc):
        """Always drain stderr; bound each message and rate to avoid pipe stalls."""
        last=-math.inf;suppressed=0
        try:
            while True:
                line=proc.stderr.readline(512)
                if not line:break
                now=time.monotonic()
                if now-last>=.5:
                    self.diagnostic('capture_stderr',pid=proc.pid,
                        text=line.decode('utf-8',errors='replace').strip()[:512],suppressed=suppressed)
                    last=now;suppressed=0
                else:suppressed+=1
        except (OSError,ValueError):pass
        finally:
            if suppressed:self.diagnostic('stderr_suppressed',pid=proc.pid,count=suppressed)

    def touch(self):
        with self.cv:
            self.demand = time.monotonic()
            self.cv.notify_all()

    def info(self):
        with self.cv:
            now = time.monotonic()
            age = self.source_age + now - self.received if self.received else None
            fps = (
                (len(self.ticks) - 1) / (self.ticks[-1] - self.ticks[0])
                if len(self.ticks) > 1 and age < 1.5
                else 0.0
            )
            return dict(
                connected=age is not None and age < 1.5,
                frame_id=self.seq,
                age_s=age,
                source_fps=round(fps, 1),
                max_fps=10,
                width=self.width,
                quality=self.quality,
                age_origin=self.age_origin+'_plus_round_trip',
                backend=self.backend,
                error=self.error,
            )

    def frame(self, after, photo=False):
        self.touch()
        until = time.monotonic() + 1.2
        with self.cv:
            if photo:self.photo_until=time.monotonic()+10
            while not self.closed.is_set():
                age = self.source_age + time.monotonic() - self.received
                if (self.jpeg is not None and age < 1.5 and self.seq != after
                        and (not photo or (self.width==960 and self.quality==75))):
                    return self.jpeg, self.seq, age, self.info()["source_fps"]
                left = until - time.monotonic()
                if left <= 0:
                    return None
                self.cv.wait(left)

    @staticmethod
    def delivery_age(meta, rtt):
        # Source age is measured when the reply is ready. Waiting for a new
        # frame and encoding have already elapsed at that point, not in transit.
        source_age = meta.get('source_age_s')
        preparation = meta.get('response_time_s', 0.)
        for value in (source_age, preparation, rtt):
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError('invalid preview timing')
        if preparation > rtt + .01:
            raise ValueError('preview preparation exceeds round trip')
        return source_age + max(0., rtt - preparation)

    @staticmethod
    def read_exact(pipe, n):
        parts = []
        while n:
            b = pipe.read(n)
            if not b:
                raise EOFError("camera ended")
            parts.append(b)
            n -= len(b)
        return b"".join(parts)

    def worker(self):
        while not self.closed.is_set():
            with self.cv:
                if time.monotonic() - self.demand > 8:
                    self.cv.wait(1)
                    continue
                self.error = "正在连接 Go2 相机"
                self.jpeg = None
                self.ticks.clear()
            proc = None
            stderr_worker = None
            missing_since = None
            try:
                cmd = (
                    "exec env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -u "
                    + shlex.quote(self.remote)
                    + " --pull-preview"
                )
                # Default command remains compatible with the installed SDK
                # capture script. Optional backend requires its matching file.
                if self.backend!='sdk_snapshot' or self.interface!='eth0':
                    cmd+=' --backend '+shlex.quote(self.backend)+' --interface '+shlex.quote(self.interface)
                proc = subprocess.Popen(
                    [
                        "ssh",
                        "-T",
                        "-o",
                        "BatchMode=yes",
                        "-o",
                        "ConnectTimeout=4",
                        "-o",
                        "ServerAliveInterval=3",
                        "-o",
                        "ServerAliveCountMax=2",
                        self.host,
                        cmd,
                    ],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    bufsize=0,
                )
                with self.cv:
                    self.proc = proc
                    self.started = time.monotonic()
                stderr_worker=threading.Thread(target=self.drain_stderr,args=(proc,),name='sec-camera-stderr',daemon=True)
                stderr_worker.start()
                self.diagnostic('capture_start',pid=proc.pid,backend=self.backend,interface=self.interface)
                after=-1
                request_id=0
                while not self.closed.is_set():
                    began=time.monotonic()
                    photo=began<self.photo_until
                    width,quality=(960,75) if photo else (640,55)
                    request_id+=1
                    request=dict(request_id=request_id,after=after,width=width,quality=quality)
                    proc.stdin.write(json.dumps(request).encode()+b'\n');proc.stdin.flush()
                    m,n=struct.unpack('<II',self.read_exact(proc.stdout,8))
                    if not 2<=m<=4096 or not 0<=n<=2000000:raise ValueError('invalid preview payload')
                    meta=json.loads(self.read_exact(proc.stdout,m))
                    jpg = self.read_exact(proc.stdout, n)
                    if meta.get('protocol')!=2 or meta.get('request_id')!=request_id:
                        raise ValueError('preview protocol mismatch')
                    if self.backend=='unitree_udp' and (meta.get('backend')!=self.backend or meta.get('age_origin')!=self.age_origin):
                        raise ValueError('official video backend metadata mismatch')
                    if self.backend=='sdk_snapshot' and meta.get('backend','sdk_snapshot')!='sdk_snapshot':
                        raise ValueError('camera backend mismatch')
                    if not n:
                        if missing_since is None:
                            missing_since=time.monotonic()
                            self.diagnostic('source_no_frame',pid=proc.pid,request_id=request_id)
                        self.closed.wait(.1);continue
                    source_age=meta.get('source_age_s')
                    seq=meta.get('sequence')
                    if (type(seq) is not int or seq<=after or type(source_age) not in (int,float)
                            or not math.isfinite(source_age) or source_age<0
                            or meta.get('width')!=width or meta.get('quality')!=quality):
                        raise ValueError('invalid preview age or identity')
                    after=seq
                    if not jpg.startswith(b"\xff\xd8") or not jpg.endswith(b"\xff\xd9"):
                        raise ValueError("invalid JPEG")
                    rtt=time.monotonic()-began
                    age=self.delivery_age(meta,rtt)
                    if age>=1.5:
                        if missing_since is None:
                            missing_since=time.monotonic()
                            self.diagnostic('stale_delivery',pid=proc.pid,age_s=age,rtt_s=rtt,source_age_s=source_age)
                        with self.cv:
                            self.error='视频传输过慢，已丢弃过期画面'
                        continue
                    if missing_since is not None:
                        self.diagnostic('frames_resumed',pid=proc.pid,waiting_s=time.monotonic()-missing_since,rtt_s=rtt,source_age_s=source_age)
                        missing_since=None
                    with self.cv:
                        now = time.monotonic()
                        self.jpeg = jpg
                        self.seq += 1
                        self.received = now
                        self.source_age = age
                        self.width,self.quality=width,quality
                        self.ticks.append(now)
                        self.error = None
                        self.cv.notify_all()
                    self.closed.wait(max(0.,.1-(time.monotonic()-began)))
            except (OSError, EOFError, ValueError, struct.error) as exc:
                self.diagnostic('capture_error',pid=proc.pid if proc else None,error=type(exc).__name__,detail=str(exc)[:300])
                with self.cv:
                    self.error = "相机未连接，正在重试"
                    self.jpeg = None
                    self.cv.notify_all()
            finally:
                if proc is not None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    if stderr_worker:stderr_worker.join(timeout=1)
                    if proc.stderr and (stderr_worker is None or not stderr_worker.is_alive()):proc.stderr.close()
                    self.diagnostic('capture_exit',pid=proc.pid,returncode=proc.returncode)
                    if proc.stdout:
                        proc.stdout.close()
                    if proc.stdin:
                        proc.stdin.close()
                with self.cv:
                    self.proc = None
            self.closed.wait(2)

    def watchdog(self):
        while not self.closed.wait(1):
            with self.cv:
                p = self.proc
                now = time.monotonic()
                idle = now - self.demand > 8
                stale = (
                    p is not None
                    and now - max(self.received, getattr(self, "started", now)) > 7
                )
                if p is not None and (idle or stale):
                    if p.poll() is None:
                        self.diagnostic('capture_terminate',pid=p.pid,reason='no_viewer' if idle else 'no_fresh_frame_7s',
                            since_frame_s=now-max(self.received,getattr(self,'started',now)))
                    p.terminate()

    def close(self, timeout=3.0):
        self.closed.set()
        with self.cv:
            if self.proc is not None:
                self.proc.terminate()
            self.cv.notify_all()
        return self._workers.close(timeout)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--port", type=int, default=8903)
    args = ap.parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = load_config(cfg_path, "camera")
    data = (cfg_path.parent / cfg.get("data_dir", "data")).resolve()
    lock = open(data / "camera_service.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    token = json.loads((data / "access_token.json").read_text())["token"]
    diagnostic_logger=logging.Logger('sec-camera-diagnostics')
    diagnostic_handler=RotatingFileHandler(data/'camera_diagnostics.jsonl',maxBytes=262144,backupCount=2,encoding='utf-8')
    diagnostic_handler.setFormatter(logging.Formatter('%(message)s'))
    diagnostic_logger.addHandler(diagnostic_handler)
    camera = Camera(cfg, autostart=False, diagnostic_logger=diagnostic_logger)
    server = None
    try:
        camera.start_workers()
        origins = {
            f"http://{h}:{cfg.get('port', 8902)}"
            for h in (cfg.get("public_host", "127.0.0.1"), "127.0.0.1", "localhost")
        }
        Handler = make_handler(camera, token, origins)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
        server = ThreadingHTTPServer((cfg.get("bind", "0.0.0.0"), args.port), Handler)
        print("SEC_CAMERA_READY", args.port, flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        camera.close()
        if server is not None:
            server.server_close()
        lock.close()
        diagnostic_handler.close()


if __name__ == "__main__":
    main()
