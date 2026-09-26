"""语音仿真页：浏览器麦克风 → go2_deploy 听写/发令 → MuJoCo 仿真。

三维画面用与技能演示相同的 Viser 网格，播报 wav 送回浏览器。

  ./newtest/run.sh voice --port 8084
"""

from __future__ import annotations

import newtest.bootstrap  # noqa: F401

import argparse
import base64
import hashlib
import json
import os
import queue
import signal
import struct
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

DEPLOY = Path(__file__).resolve().parents[2] / "go2_deploy"
VOICE_PY = DEPLOY / ".venv-voice" / "bin" / "python"
WORKER = Path(__file__).resolve().parent / "worker.py"
PAGE = Path(__file__).resolve().parent / "static" / "index.html"
POSE_BIN = DEPLOY / "build" / "go2_pose_dump"
SCENE = DEPLOY / "scenes" / "scene_nav.xml"
RUN_SIM = DEPLOY / "run_sim.sh"
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

SAMPLE_RATE = 16000
MIN_RMS = 0.006
NOISE_RATIO = 2.5
SILENCE_S = 0.40
MIN_SPEECH_S = 0.28
MAX_SPEECH_S = 8.0
CALIBRATE_S = 0.4


def _rms(pcm: bytes) -> float:
    if len(pcm) < 2:
        return 0.0
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))


class PoseView:
    def __init__(self, view) -> None:
        self.view = view
        self.proc: subprocess.Popen | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        if not POSE_BIN.is_file():
            print(f"[voice] 缺少 {POSE_BIN}，浏览器里暂时看不到仿真姿态", flush=True)
            return
        env = os.environ.copy()
        lib = str(Path.home() / "local" / "mujoco-3.2.7" / "lib")
        env["LD_LIBRARY_PATH"] = lib + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        self.proc = subprocess.Popen(
            [str(POSE_BIN), str(SCENE)],
            cwd=str(DEPLOY),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        threading.Thread(target=self._read, name="go2-pose", daemon=True).start()

    def _read(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for raw in self.proc.stdout:
            if self._stop.is_set():
                break
            try:
                msg = json.loads(raw.decode("utf-8", "replace"))
            except Exception:
                continue
            bodies = msg.get("bodies") or {}
            if bodies:
                try:
                    self.view.update_from_poses(bodies)
                except Exception:
                    pass

    def stop(self) -> None:
        self._stop.set()
        _kill(self.proc)


class SimProcess:
    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None

    def start(self) -> str:
        if _listening("lo") and _pgrep("go2_deploy"):
            return "检测到已有仿真，直接接入。"
        if not RUN_SIM.is_file():
            return "缺少 run_sim.sh，无法启动仿真。"
        env = os.environ.copy()
        env.setdefault("DISPLAY", ":0")
        env["PYTHONUNBUFFERED"] = "1"
        log_dir = Path(__file__).resolve().parents[1] / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        log_f = open(log_dir / "voice-sim.log", "wb", buffering=0)
        self.proc = subprocess.Popen(
            ["bash", str(RUN_SIM), "agent"],
            cwd=str(DEPLOY),
            env=env,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        return "正在启动 MuJoCo 仿真，并自动进入可执行指令的状态。"

    def stop(self) -> None:
        _kill(self.proc)


class BrainWorker:
    def __init__(self) -> None:
        self.proc: subprocess.Popen | None = None
        self.ready = False
        self._out: queue.Queue = queue.Queue()
        self._write_lock = threading.Lock()

    def start(self) -> None:
        if not VOICE_PY.is_file():
            print(f"[voice] 缺少语音环境 {VOICE_PY}", flush=True)
            return
        self.proc = subprocess.Popen(
            [str(VOICE_PY), str(WORKER)],
            cwd=str(DEPLOY),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            bufsize=1,
            text=True,
        )
        threading.Thread(target=self._read, name="go2-brain", daemon=True).start()

    def _read(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            if not line.startswith("{"):
                print(f"[voice-brain] {line}", flush=True)
                continue
            try:
                msg = json.loads(line)
            except Exception:
                print(f"[voice-brain] {line}", flush=True)
                continue
            if msg.get("ready"):
                self.ready = True
                print("[voice] 听写与发令已就绪", flush=True)
                continue
            self._out.put(msg)

    def submit(self, pcm: bytes) -> None:
        if self.proc is None or self.proc.stdin is None or self.proc.poll() is not None:
            self._out.put({"error": "语音进程未启动"})
            return
        payload = json.dumps({"pcm": base64.b64encode(pcm).decode("ascii")})
        with self._write_lock:
            self.proc.stdin.write(payload + "\n")
            self.proc.stdin.flush()

    def poll(self):
        try:
            return self._out.get_nowait()
        except queue.Empty:
            return None

    def stop(self) -> None:
        _kill(self.proc)


class UtteranceVad:
    def __init__(self) -> None:
        self.noise = 0.0
        self.calib = bytearray()
        self.speaking = False
        self.voiced = bytearray()
        self.speech_s = 0.0
        self.silence_s = 0.0

    def push(self, pcm: bytes):
        if not pcm:
            return None
        dur = len(pcm) / 2 / SAMPLE_RATE
        level = _rms(pcm)
        if len(self.calib) < int(CALIBRATE_S * SAMPLE_RATE) * 2 and not self.speaking:
            self.calib.extend(pcm)
            self.noise = _rms(bytes(self.calib))
            return None
        thresh = max(MIN_RMS, self.noise * NOISE_RATIO)
        if not self.speaking:
            if level < thresh:
                return None
            self.speaking = True
            self.voiced = bytearray(pcm)
            self.speech_s = dur
            self.silence_s = 0.0
            return "start"
        self.voiced.extend(pcm)
        self.speech_s += dur
        if level < thresh:
            self.silence_s += dur
        else:
            self.silence_s = 0.0
        if self.speech_s >= MAX_SPEECH_S or (
            self.silence_s >= SILENCE_S and self.speech_s >= MIN_SPEECH_S
        ):
            uttered = bytes(self.voiced)
            self.speaking = False
            self.voiced.clear()
            self.speech_s = 0.0
            self.silence_s = 0.0
            return uttered
        return None

    def flush(self):
        if not self.speaking or self.speech_s < MIN_SPEECH_S:
            self.speaking = False
            self.voiced.clear()
            return None
        uttered = bytes(self.voiced)
        self.speaking = False
        self.voiced.clear()
        return uttered


def _pgrep(name: str) -> bool:
    try:
        out = subprocess.check_output(["pgrep", "-f", name], text=True)
    except Exception:
        return False
    return bool(out.strip())


def _listening(iface: str) -> bool:
    return True if iface == "lo" and _pgrep("unitree_mujoco") else False


def _kill(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        proc.terminate()


def _ws_accept(key: str) -> str:
    digest = hashlib.sha1((key + WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def _read_frame(stream):
    hdr = _read_exact(stream, 2)
    if hdr is None:
        return None
    opcode = hdr[0] & 0x0F
    length = hdr[1] & 0x7F
    if length == 126:
        raw = _read_exact(stream, 2)
        if raw is None:
            return None
        length = struct.unpack(">H", raw)[0]
    elif length == 127:
        raw = _read_exact(stream, 8)
        if raw is None:
            return None
        length = struct.unpack(">Q", raw)[0]
    mask = _read_exact(stream, 4) if hdr[1] & 0x80 else b""
    data = _read_exact(stream, length)
    if data is None:
        return None
    if mask:
        data = bytes(b ^ mask[i % 4] for i, b in enumerate(data))
    return opcode, data


def _read_exact(stream, n: int):
    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = stream.read(n - len(buf))
        except Exception:
            return None
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _write_frame(stream, opcode: int, data: bytes, lock: threading.Lock) -> None:
    n = len(data)
    if n < 126:
        hdr = bytes([0x80 | opcode, n])
    elif n < 65536:
        hdr = bytes([0x80 | opcode, 126]) + struct.pack(">H", n)
    else:
        hdr = bytes([0x80 | opcode, 127]) + struct.pack(">Q", n)
    with lock:
        stream.write(hdr + data)
        stream.flush()


class Session:
    def __init__(self, brain: BrainWorker) -> None:
        self.brain = brain
        self.vad = UtteranceVad()
        self.listening = False
        self.lock = threading.Lock()
        self.sock = None
        self.rfile = None
        self.wfile = None

    def send(self, payload: dict) -> None:
        wfile = self.wfile
        if wfile is None:
            return
        try:
            _write_frame(wfile, 1, json.dumps(payload, ensure_ascii=False).encode("utf-8"), self.lock)
        except OSError:
            pass

    def handle(self, rfile, wfile) -> None:
        self.rfile = rfile
        self.wfile = wfile
        self.sock = wfile
        self.send({"type": "status", "text": "听写模型加载中…" if not self.brain.ready else "按住按钮说话。"})
        threading.Thread(target=self._pump_results, daemon=True).start()
        try:
            while True:
                frame = _read_frame(rfile)
                if frame is None:
                    break
                opcode, data = frame
                if opcode == 0x8:
                    break
                if opcode == 1:
                    self._on_text(data)
                elif opcode == 2 and self.listening:
                    self._on_pcm(data)
        finally:
            self.sock = None
            self.wfile = None
            self.rfile = None

    def _on_text(self, data: bytes) -> None:
        try:
            msg = json.loads(data.decode("utf-8"))
        except Exception:
            return
        if msg.get("type") != "listen":
            return
        self.listening = bool(msg.get("on"))
        if self.listening:
            self.send({"type": "status", "text": "正在听…"})
            return
        uttered = self.vad.flush()
        if uttered:
            self._submit(uttered)
        else:
            self.send({"type": "status", "text": "按住按钮说话。"})

    def _on_pcm(self, pcm: bytes) -> None:
        event = self.vad.push(pcm)
        if event == "start":
            self.send({"type": "status", "text": "听到声音…"})
        elif isinstance(event, (bytes, bytearray)):
            self._submit(bytes(event))

    def _submit(self, pcm: bytes) -> None:
        if not self.brain.ready:
            self.send({"type": "error", "text": "听写模型还在加载，请稍后再说。"})
            return
        self.send({"type": "status", "text": "正在识别并下达动作…"})
        try:
            self.brain.submit(pcm)
        except Exception as exc:
            self.send({"type": "error", "text": str(exc)})

    def _pump_results(self) -> None:
        while self.sock is not None:
            msg = self.brain.poll()
            if msg is None:
                time.sleep(0.05)
                continue
            if msg.get("error"):
                self.send({"type": "error", "text": str(msg["error"])})
                continue
            text = str(msg.get("text") or "")
            speak = str(msg.get("speak") or "")
            self.send({"type": "transcript", "text": text, "speak": speak})
            if msg.get("wav_b64"):
                self.send({"type": "audio", "wav_b64": msg["wav_b64"]})
            self.send({"type": "status", "text": "动作已下发。" if text else "没有识别到内容。"})


def make_handler(session: Session, viser_port: int):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?", 1)[0] == "/ws":
                self._upgrade()
                return
            if self.path.split("?", 1)[0] not in ("/", "/index.html"):
                self.send_error(404)
                return
            html = PAGE.read_text(encoding="utf-8").replace(
                "window.VISER_PORT || 8184",
                str(viser_port),
            )
            body = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _upgrade(self) -> None:
            key = self.headers.get("Sec-WebSocket-Key", "")
            if not key:
                self.send_error(400)
                return
            self.send_response(101)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", _ws_accept(key))
            self.end_headers()
            self.wfile.flush()
            session.handle(self.rfile, self.wfile)

        def log_message(self, fmt, *args):
            print(f"[voice] {self.address_string()} - {fmt % args}", flush=True)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="浏览器语音仿真")
    parser.add_argument("--port", type=int, default=8084)
    parser.add_argument("--viser-port", type=int, default=8184)
    parser.add_argument("--cpu", action="store_true", default=False)
    args = parser.parse_args()

    import viser

    from newtest.common.go2_meshes import load_go2_body_meshes
    from newtest.common.viser_robot import RobotViserView

    server = viser.ViserServer(host="0.0.0.0", port=int(args.viser_port))
    meshes = load_go2_body_meshes()
    view = RobotViserView(server, meshes)
    with server.gui.add_folder("语音仿真"):
        server.gui.add_markdown(
            "对页面上的按钮按住说话。仿真会自动进入可执行指令的状态。"
        )

    sim = SimProcess()
    pose = PoseView(view)
    brain = BrainWorker()
    note = sim.start()
    print(f"[voice] {note}", flush=True)
    time.sleep(1.0)
    pose.start()
    brain.start()
    session = Session(brain)

    httpd = ThreadingHTTPServer(("0.0.0.0", int(args.port)), make_handler(session, int(args.viser_port)))
    print(f"[voice] 页面 http://localhost:{args.port}", flush=True)
    print(f"[voice] 三维 http://localhost:{args.viser_port}", flush=True)

    def _shutdown(*_args):
        print("\n[voice] 退出", flush=True)
        pose.stop()
        brain.stop()
        sim.stop()
        os._exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    try:
        httpd.serve_forever()
    finally:
        pose.stop()
        brain.stop()
        sim.stop()
        httpd.shutdown()


if __name__ == "__main__":
    main()
