#!/usr/bin/env python3
"""FunASR 听写：麦克风 → 文字。

仿真默认用电脑 USB 麦（自动选 USB/PnP，不用板载 Analog）。
真机先试狗麦（DDS/UDP/Jetson）；几秒内没有 PCM 则回退同一块 USB 麦。

默认只转写。实时发令请走 voice_agent.py（DeepSeek Flash，不经 Cursor）。
可选回调 ON_UTTERANCE(text)，由同一进程的脑消费，避免再开终端。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2
CHANNELS = 1
CHUNK_MS = 100
CHUNK_BYTES = SAMPLE_RATE * SAMPLE_WIDTH * CHANNELS * CHUNK_MS // 1000
DEFAULT_UTTERANCE_FILE = "/tmp/go2_voice_utterance.jsonl"
DEFAULT_OFFSET_FILE = "/tmp/go2_voice_offset"
DEFAULT_LATEST_FILE = "/tmp/go2_voice_latest.txt"
DEFAULT_HOTWORDS = "往前跑 往后走 后空翻 立定跳 原地跳 小跑 转圈 急停 走路 奔跑 跳一下"

TAG_RE = re.compile(r"<\|[^|]*\|>")
NOISE_TEXT_RE = re.compile(r"^(嗯+|啊+|哦+|呃+|呀+|唔+|哈+|嘿+|额+)$")

# voice_agent 会把可调用对象挂到这里；publish 在写出 UTTERANCE 后立刻回调。
ON_UTTERANCE = None


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def clean_asr_text(raw: str) -> str:
    text = TAG_RE.sub("", raw or "")
    text = re.sub(r"\s+", " ", text).strip()
    text = text.strip("。．.，,！!？?；;：:")
    return text


def is_noise_text(text: str) -> bool:
    if len(text) < 2:
        return True
    compact = re.sub(r"[\s，。！？、,.!?]", "", text)
    return (not compact) or bool(NOISE_TEXT_RE.match(compact))


def rms_int16(chunk: bytes) -> float:
    if len(chunk) < 2:
        return 0.0
    n = len(chunk) // 2
    samples = struct.unpack("<" + "h" * n, chunk[: n * 2])
    acc = 0.0
    for s in samples:
        acc += float(s) * float(s)
    return (acc / n) ** 0.5 / 32768.0


def emit(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def append_utterance(path: Path, source: str, text: str, extra: dict | None = None) -> None:
    rec = {"ts": utc_now(), "source": source, "text": text}
    if extra:
        rec.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_latest(path: Path, text: str) -> None:
    path.write_text(text + "\n", encoding="utf-8")


def drain_utterances(utterance_file: Path, offset_file: Path) -> int:
    if not utterance_file.is_file():
        emit("VOICE_DRAIN empty")
        return 0
    try:
        offset = int(offset_file.read_text(encoding="utf-8").strip() or "0")
    except (OSError, ValueError):
        offset = 0
    data = utterance_file.read_bytes()
    if offset > len(data):
        offset = 0
    new = data[offset:]
    if not new:
        emit("VOICE_DRAIN empty")
        return 0
    text = new.decode("utf-8", errors="replace")
    n = 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            utter = rec.get("text", "")
        except json.JSONDecodeError:
            utter = line
        if utter:
            emit("UTTERANCE: " + utter)
            n += 1
    offset_file.write_text(str(len(data)), encoding="utf-8")
    emit(f"VOICE_DRAIN count={n}")
    return n


def list_devices() -> None:
    emit("=== ALSA capture (arecord -l) ===")
    try:
        out = subprocess.check_output(["arecord", "-l"], text=True, stderr=subprocess.STDOUT)
        emit(out.rstrip() or "(empty)")
    except (OSError, subprocess.CalledProcessError) as e:
        emit(f"arecord 失败: {e}")
    emit("=== PulseAudio sources ===")
    try:
        out = subprocess.check_output(["pactl", "list", "short", "sources"], text=True)
        emit(out.rstrip() or "(none)")
    except (OSError, subprocess.CalledProcessError):
        emit("(pactl 不可用)")
    try:
        import sounddevice as sd

        emit("=== sounddevice ===")
        emit(str(sd.query_devices()))
    except Exception as e:
        emit(f"sounddevice 不可用: {e}")
    emit(
        "仿真: 默认 USB/PnP 麦。真机: --source go2 先试狗麦，无 PCM 则回退 USB 麦。"
        "也可用 --source stdin 灌 16kHz s16le 单声道 PCM。"
    )
    usb = pick_usb_arecord_device()
    if usb:
        emit(f"检测到 USB 采集设备: {usb}")
    else:
        emit("未检测到 USB 采集设备，将回退板载 Analog。")


class PcmReader:
    def __init__(self, stream):
        self.stream = stream

    def read(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.stream.read(n - len(buf))
            if not chunk:
                return buf
            buf += chunk
        return buf

    def close(self) -> None:
        pass


class ArecordReader(PcmReader):
    def __init__(self, device: str):
        self.proc = subprocess.Popen(
            [
                "arecord",
                "-D",
                device,
                "-f",
                "S16_LE",
                "-r",
                str(SAMPLE_RATE),
                "-c",
                "1",
                "-t",
                "raw",
                "-q",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if self.proc.stdout is None:
            raise RuntimeError("arecord 没有 stdout")
        time.sleep(0.2)
        if self.proc.poll() is not None:
            err = (self.proc.stderr.read() if self.proc.stderr else b"").decode("utf-8", "replace")
            raise RuntimeError(f"arecord 启动失败 device={device}: {err.strip()}")
        super().__init__(self.proc.stdout)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class SoundDeviceReader:
    def __init__(self, device):
        import sounddevice as sd

        self._sd = sd
        self.q = __import__("queue").Queue()
        self.stream = sd.RawInputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=SAMPLE_RATE * CHUNK_MS // 1000,
            device=device,
            callback=self._callback,
        )
        self.stream.start()

    def _callback(self, indata, frames, time_info, status):
        self.q.put(bytes(indata))

    def read(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            buf += self.q.get()
        return buf[:n]

    def close(self) -> None:
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass


def pick_usb_arecord_device() -> str:
    env = os.environ.get("GO2_VOICE_DEVICE", "").strip()
    if env:
        return env
    try:
        out = subprocess.check_output(["arecord", "-l"], text=True, stderr=subprocess.STDOUT)
    except (OSError, subprocess.CalledProcessError):
        return ""
    for line in out.splitlines():
        if not line.lower().startswith("card "):
            continue
        if not re.search(r"USB|PnP|Headset|Dongle|C-Media|Jabra|Logitech", line, re.I):
            continue
        m = re.match(r"card\s+(\d+):.*device\s+(\d+):", line)
        if m:
            return f"plughw:{m.group(1)},{m.group(2)}"
    return ""


def open_pc_reader(device: str, backend: str):
    usb = pick_usb_arecord_device()
    if device in ("", "default", "auto"):
        device = usb or "plughw:0,0"
    if backend == "stdin":
        return PcmReader(sys.stdin.buffer), "stdin"
    if backend == "sounddevice":
        return SoundDeviceReader(None if device in ("", "default") else device), f"sounddevice:{device}"
    if backend == "arecord":
        return ArecordReader(device), f"arecord:{device}"
    if backend == "auto":
        if device not in ("", "default"):
            try:
                return ArecordReader(device), f"arecord:{device}"
            except Exception as e:
                emit(f"WARN arecord device={device} 失败: {e}")
        try:
            return SoundDeviceReader(None), "sounddevice:default"
        except Exception as e:
            emit(f"WARN sounddevice 失败: {e}，改用 arecord")
        for cand in (device, usb, "default", "plughw:0,0", "hw:0,0"):
            if not cand:
                continue
            try:
                return ArecordReader(cand), f"arecord:{cand}"
            except Exception as e:
                emit(f"WARN arecord {cand} 失败: {e}")
        raise RuntimeError("打不开任何麦克风。先运行 --list-devices，或改用 --source stdin")
    raise ValueError(backend)


def iface_ipv4(name: str) -> str:
    import fcntl
    import socket as smod

    sock = smod.socket(smod.AF_INET, smod.SOCK_DGRAM)
    try:
        packed = struct.pack("256s", name.encode("utf-8")[:15])
        info = fcntl.ioctl(sock.fileno(), 0x8915, packed)
        return smod.inet_ntoa(info[20:24])
    except OSError as e:
        raise RuntimeError(
            f"网口 {name} 没有 IPv4。真机请先按 REAL_DEPLOY.md 设 192.168.123.99/24"
        ) from e
    finally:
        sock.close()


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


class ProcPcmReader(PcmReader):
    def __init__(self, cmd: list[str], label: str, first_timeout_s: float = 3.0):
        emit("VOICE_SPAWN " + " ".join(cmd))
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        if self.proc.stdout is None:
            raise RuntimeError(f"{label} 没有 stdout")
        super().__init__(self.proc.stdout)
        self.label = label
        self._armed = False
        self._first_timeout_s = first_timeout_s
        t = threading.Thread(target=self._pump_stderr, daemon=True)
        t.start()
        time.sleep(0.4)
        if self.proc.poll() is not None:
            raise RuntimeError(
                f"{label} 立刻退出（网口名或 DDS 失败，见上方 GO2_MIC 日志）"
            )

    def _pump_stderr(self) -> None:
        if self.proc.stderr is None:
            return
        for raw in self.proc.stderr:
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                emit("GO2_MIC " + line)

    def read(self, n: int) -> bytes:
        if not self._armed:
            import select

            r, _, _ = select.select([self.stream], [], [], self._first_timeout_s)
            if not r:
                self.close()
                raise TimeoutError(
                    f"{self.label} {self._first_timeout_s:.0f}s 内没有 PCM。"
                    "检查网口、ping 192.168.123.161，以及狗是否开机。"
                )
            self._armed = True
        data = super().read(n)
        if not data and self.proc.poll() is not None:
            return b""
        return data

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class Go2UdpReader:
    GROUP = "239.168.123.161"
    PORT = 5555

    def __init__(self, iface: str, first_timeout_s: float = 3.0):
        import socket as smod

        ip = iface_ipv4(iface)
        self.sock = smod.socket(smod.AF_INET, smod.SOCK_DGRAM, smod.IPPROTO_UDP)
        self.sock.setsockopt(smod.SOL_SOCKET, smod.SO_REUSEADDR, 1)
        self.sock.bind(("", self.PORT))
        mreq = struct.pack("=4s4s", smod.inet_aton(self.GROUP), smod.inet_aton(ip))
        self.sock.setsockopt(smod.IPPROTO_IP, smod.IP_ADD_MEMBERSHIP, mreq)
        self.sock.settimeout(first_timeout_s)
        self._buf = bytearray()
        self._armed = False
        self._first_timeout_s = first_timeout_s
        emit(f"VOICE_GO2_UDP {self.GROUP}:{self.PORT} iface={iface} ip={ip}")

    def read(self, n: int) -> bytes:
        while len(self._buf) < n:
            try:
                pkt, _ = self.sock.recvfrom(4096)
            except TimeoutError as e:
                if not self._armed:
                    raise TimeoutError(
                        "Go2 UDP 组播无数据。消费级 Go2 往往没有机载麦；将按开关回退 USB 麦"
                    ) from e
                need = n - len(self._buf)
                if need > 0:
                    self._buf.extend(b"\x00" * need)
                break
            if pkt:
                self._armed = True
                self.sock.settimeout(1.0)
                self._buf.extend(pkt)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def close(self) -> None:
        try:
            self.sock.close()
        except Exception:
            pass


def open_go2_reader(args: argparse.Namespace):
    iface = args.iface or os.environ.get("GO2_NET_IFACE", "")
    if not iface:
        raise RuntimeError(
            "真机听写需要网口名：bash scripts/listen_voice.sh --source go2 --iface enp2s0"
        )
    backend = args.go2_backend
    dump = None
    for cand in (repo_root() / "build" / "go2_mic_dump", repo_root() / "build_mic" / "go2_mic_dump"):
        if cand.is_file():
            dump = cand
            break
    host = args.go2_host
    user = args.go2_user
    errors: list[str] = []

    def try_dds():
        if dump is None:
            raise FileNotFoundError(
                "没有 go2_mic_dump。在本目录执行: cmake -S . -B build_mic && cmake --build build_mic -j --target go2_mic_dump"
            )
        mode = "dds" if backend == "dds" else "auto"
        return ProcPcmReader([str(dump), iface, mode], f"go2_mic_dump:{mode}")

    def try_udp():
        return Go2UdpReader(iface)

    def try_jetson():
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=5",
            f"{user}@{host}",
            "arecord -f S16_LE -r 16000 -c 1 -t raw -q",
        ]
        return ProcPcmReader(cmd, f"jetson:{user}@{host}")

    order = {
        "auto": [try_dds, try_udp, try_jetson],
        "dds": [try_dds],
        "udp": [try_udp],
        "jetson": [try_jetson],
    }.get(backend)
    if order is None:
        raise ValueError(backend)
    for fn in order:
        try:
            reader = fn()
            return reader, f"go2:{backend if backend != 'auto' else fn.__name__.replace('try_', '')}"
        except Exception as e:
            errors.append(f"{fn.__name__}: {e}")
            emit(f"WARN {e}")
    if getattr(args, "go2_fallback_pc", True):
        emit("WARN 狗麦 DDS/UDP/Jetson 都没有 PCM，回退电脑 USB 麦克风")
        return open_pc_reader(args.device, args.backend)
    raise RuntimeError(
        "打不开机器狗麦克风。\n  " + "\n  ".join(errors)
    )


class AsrEngine:
    def __init__(self, model: str, device: str, language: str, hotword: str):
        self.language = language
        self.hotword = hotword
        try:
            from funasr import AutoModel
        except ImportError as e:
            raise RuntimeError(
                "未安装 funasr。请先运行: bash scripts/setup_voice.sh"
            ) from e
        emit(f"VOICE_LOADING model={model} device={device}")
        kwargs = {"model": model, "device": device, "disable_update": True}
        self.model = AutoModel(**kwargs)
        self._post = None
        try:
            from funasr.utils.postprocess_utils import rich_transcription_postprocess

            self._post = rich_transcription_postprocess
        except Exception:
            self._post = None

    def transcribe(self, pcm: bytes) -> str:
        import numpy as np

        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        kwargs = {
            "input": audio,
            "cache": {},
            "language": self.language,
            "use_itn": True,
            "batch_size_s": 20,
        }
        if self.hotword:
            kwargs["hotword"] = self.hotword
        res = self.model.generate(**kwargs)
        raw = ""
        if res:
            raw = str(res[0].get("text") or "")
        if self._post:
            try:
                raw = self._post(raw)
            except Exception:
                pass
        return clean_asr_text(raw)


def pick_asr_device(requested: str) -> str:
    if requested and requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


def go2_not_ready() -> None:
    emit("ERROR: 真机听写需要网口名才能先试狗麦。")
    emit("用法: bash scripts/listen_voice_real.sh <接狗网口>")
    emit("网口名与 run_real.sh 第二个参数相同，例如 enp2s0。狗麦无 PCM 时会自动改 USB 麦。")
    raise SystemExit(2)


def publish(text: str, source: str, utterance_file: Path, latest_file: Path) -> None:
    if is_noise_text(text):
        emit(f"VOICE_SKIP noise text={text!r}")
        return
    emit("UTTERANCE: " + text)
    cb = ON_UTTERANCE
    if cb is not None:
        try:
            cb(text)
        except Exception as e:
            emit(f"ERROR utterance callback: {e}")
    try:
        append_utterance(utterance_file, source, text)
        write_latest(latest_file, text)
    except OSError as e:
        emit(f"WARN utterance file: {e}")


def transcribe_wav(engine: AsrEngine, wav_path: Path) -> str:
    import wave

    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            emit("WARN: 期望 16-bit mono；将按原始帧转写")
        pcm = wf.readframes(wf.getnframes())
        rate = wf.getframerate()
    if rate != SAMPLE_RATE:
        emit(f"WARN: wav 采样率 {rate} != {SAMPLE_RATE}，FunASR 会再采样")
        import numpy as np

        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if rate != SAMPLE_RATE and audio.size:
            n_tgt = int(round(audio.size * SAMPLE_RATE / rate))
            x_old = np.linspace(0.0, 1.0, audio.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, n_tgt, endpoint=False)
            audio = np.interp(x_new, x_old, audio).astype(np.float32)
            pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    return engine.transcribe(pcm)


def run_stream(args: argparse.Namespace, engine: AsrEngine | None) -> None:
    utterance_file = Path(args.utterance_file)
    latest_file = Path(args.latest_file)
    if args.source == "go2":
        reader, opened = open_go2_reader(args)
        hint = "先对机器狗说话；若已回退 USB 麦，请对电脑 USB 耳机麦说话。说完停顿后出 UTTERANCE。Ctrl+C 退出。"
    else:
        backend = "stdin" if args.source == "stdin" else args.backend
        reader, opened = open_pc_reader(args.device, backend)
        hint = "对电脑 USB 麦克风说话；说完停顿后会出 UTTERANCE。Ctrl+C 退出。"
    emit(
        f"VOICE_READY source={args.source} capture={opened} "
        f"requested_device={args.device} file={utterance_file}"
    )
    emit(hint)
    noise_rms = 0.0
    calib_chunks = max(1, int(args.calibrate_s * 1000 / CHUNK_MS))
    for i in range(calib_chunks):
        chunk = reader.read(CHUNK_BYTES)
        if len(chunk) < CHUNK_BYTES:
            emit("ERROR: 麦克风在校准阶段就断了")
            reader.close()
            raise SystemExit(1)
        noise_rms += rms_int16(chunk)
    noise_rms /= calib_chunks
    thresh = max(args.min_rms, noise_rms * args.noise_ratio)
    emit(f"VOICE_VAD noise_rms={noise_rms:.4f} thresh={thresh:.4f}")

    speaking = False
    voiced = bytearray()
    silence_ms = 0
    speech_ms = 0
    try:
        while True:
            chunk = reader.read(CHUNK_BYTES)
            if len(chunk) < CHUNK_BYTES:
                emit("VOICE_EOF")
                break
            level = rms_int16(chunk)
            if not speaking:
                if level >= thresh:
                    speaking = True
                    voiced = bytearray(chunk)
                    silence_ms = 0
                    speech_ms = CHUNK_MS
                    emit("VOICE_START")
            else:
                voiced.extend(chunk)
                speech_ms += CHUNK_MS
                if level < thresh:
                    silence_ms += CHUNK_MS
                else:
                    silence_ms = 0
                end = False
                if speech_ms >= args.max_s * 1000:
                    end = True
                elif silence_ms >= args.silence_ms and speech_ms >= args.min_s * 1000:
                    end = True
                if end:
                    emit(f"VOICE_END speech_ms={speech_ms}")
                    if engine is None:
                        emit("UTTERANCE: (vad-only, no asr)")
                    else:
                        try:
                            text = engine.transcribe(bytes(voiced))
                            publish(text, args.source, utterance_file, latest_file)
                        except Exception as e:
                            emit(f"ERROR asr: {e}")
                    speaking = False
                    voiced.clear()
                    silence_ms = 0
                    speech_ms = 0
                    if args.once:
                        break
    except KeyboardInterrupt:
        emit("VOICE_STOP")
    finally:
        reader.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Go2 FunASR 听写（仿真 USB 麦 / 真机狗麦失败则 USB）")
    p.add_argument(
        "--source",
        choices=("pc", "stdin", "go2", "wav"),
        default="pc",
        help="pc=本机 USB 麦（仿真）；stdin=PCM 管道；go2=先狗麦后 USB；wav=文件自测",
    )
    p.add_argument("--wav", default="", help="--source wav 时的音频路径")
    p.add_argument(
        "--backend",
        choices=("auto", "arecord", "sounddevice", "stdin"),
        default="auto",
        help="仅 --source pc 的采集后端",
    )
    p.add_argument(
        "--device",
        default=os.environ.get("GO2_VOICE_DEVICE", ""),
        help="arecord 设备；空则自动选 USB/PnP",
    )
    p.add_argument(
        "--iface",
        default=os.environ.get("GO2_NET_IFACE", ""),
        help="真机接狗网口名，与 run_real.sh 第二个参数相同",
    )
    p.add_argument(
        "--go2-backend",
        choices=("auto", "dds", "udp", "jetson"),
        default="auto",
        help="go2 取麦：dds=rt/audio_msg；udp=组播；jetson=SSH arecord；auto 依次试",
    )
    p.add_argument(
        "--go2-fallback-pc",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="狗麦无 PCM 时回退电脑 USB 麦（默认开）",
    )
    p.add_argument("--go2-host", default="192.168.123.18", help="狗载 Jetson 地址")
    p.add_argument("--go2-user", default="unitree", help="SSH 到 Jetson 的用户名")
    p.add_argument("--model", default="iic/SenseVoiceSmall")
    p.add_argument("--asr-device", default="auto", help="auto / cpu / cuda:0")
    p.add_argument("--language", default="zh")
    p.add_argument("--hotword", default=DEFAULT_HOTWORDS)
    p.add_argument("--utterance-file", default=DEFAULT_UTTERANCE_FILE)
    p.add_argument("--offset-file", default=DEFAULT_OFFSET_FILE)
    p.add_argument("--latest-file", default=DEFAULT_LATEST_FILE)
    p.add_argument("--min-rms", type=float, default=0.006)
    p.add_argument("--noise-ratio", type=float, default=2.5)
    p.add_argument("--calibrate-s", type=float, default=0.6)
    p.add_argument("--silence-ms", type=int, default=700)
    p.add_argument("--min-s", type=float, default=0.35)
    p.add_argument("--max-s", type=float, default=8.0)
    p.add_argument("--once", action="store_true", help="转写一句后退出")
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--drain", action="store_true", help="打印尚未消费的 UTTERANCE 并更新 offset")
    p.add_argument("--vad-only", action="store_true", help="只测麦克风/VAD，不加载 FunASR")
    p.add_argument("--publish-text", default="", help="不录音，直接写入一条转写（测 Cursor 链路）")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.list_devices:
        list_devices()
        return 0
    if args.drain:
        drain_utterances(Path(args.utterance_file), Path(args.offset_file))
        return 0
    if args.publish_text:
        publish(
            clean_asr_text(args.publish_text),
            "text",
            Path(args.utterance_file),
            Path(args.latest_file),
        )
        return 0
    if args.source == "go2" and not args.iface and not os.environ.get("GO2_NET_IFACE"):
        go2_not_ready()
    engine = None
    if not args.vad_only:
        asr_device = pick_asr_device(args.asr_device)
        engine = AsrEngine(args.model, asr_device, args.language, args.hotword)
        emit(f"VOICE_ASR_READY device={asr_device} model={args.model}")
    if args.source == "wav":
        if not args.wav:
            emit("ERROR: --source wav 需要 --wav /path/to.wav")
            return 2
        if engine is None:
            emit("ERROR: --vad-only 不能转写 wav")
            return 2
        text = transcribe_wav(engine, Path(args.wav))
        publish(text, "wav", Path(args.utterance_file), Path(args.latest_file))
        return 0
    run_stream(args, engine)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        raise SystemExit(0)
