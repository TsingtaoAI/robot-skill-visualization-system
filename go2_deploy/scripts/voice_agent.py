#!/usr/bin/env python3
"""单进程语音 agent：FunASR 听写后立刻由 DeepSeek Flash 发令（停下/打招呼除外）。

一个终端跑完，不再把 UTTERANCE 丢给 Cursor，也不再为每条指令另开 shell。
"""
from __future__ import annotations

import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import deepseek_brain as brain_mod  # noqa: E402
import listen_voice as lv  # noqa: E402


def _looks_like_iface(name: str) -> bool:
    """网口名像 enp2s0；数字（如 0.018）不是。"""
    if not name or name.startswith("-"):
        return False
    try:
        float(name)
        return False
    except ValueError:
        pass
    return name[0].isalpha()


def _wait_yolo_worker(timeout_s: float = 12.0) -> None:
    """轮询 YOLO worker 的 unix socket，直到可连接或超时。

    启动 voice_agent 时 yolo_worker 需要 ~9s 加载模型 + warmup；
    不等它 ready 就听语音，首次「找椅子」会在 make_detector 里空等。
    """
    import socket

    sock = os.environ.get("GO2_YOLO_SOCK", "/tmp/go2_yolo.sock")
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if os.path.exists(sock):
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(0.3)
                s.connect(sock)
                s.close()
                brain_mod.emit(f"YOLO_WORKER ready ({time.time() - t0:.1f}s)")
                return
            except OSError:
                pass
        time.sleep(0.3)
    brain_mod.emit(f"YOLO_WORKER not ready after {timeout_s:.0f}s; find will load locally")


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    # 不要用可选位置参数 iface：parse_known_args 会把「--min-rms 0.018」的
    # 0.018 误收成 iface，导致 listen_voice 报 expected one argument。
    raw = list(argv)
    mode = "sim"
    iface = ""
    if raw and raw[0] in ("sim", "real", "text"):
        mode = raw.pop(0)
    if mode != "text" and raw and _looks_like_iface(raw[0]):
        iface = raw.pop(0)

    p = argparse.ArgumentParser(description="Go2 语音 agent（FunASR + DeepSeek Flash）")
    p.add_argument("--text", default="", help="不录音，直接处理这一句")
    p.add_argument("--dry-run", action="store_true", help="只打印 JSON，不写命令文件")
    p.add_argument("--no-llm", action="store_true", help="不调 DeepSeek（仅停下/打招呼）")
    p.add_argument("--camera", default="", help="覆盖找物相机：sim / real")
    p.add_argument("--iface", default="", help="可选；仅 --source go2 或找物相机需要")
    args, rest = p.parse_known_args(raw)
    args.mode = mode
    args.iface = iface or args.iface
    if args.mode == "text":
        bits = list(rest)
        rest = []
        if not args.text:
            args.text = " ".join(bits).strip()
    return args, rest


def start_worker(brain: brain_mod.Brain) -> tuple[queue.Queue, threading.Thread]:
    q: queue.Queue = queue.Queue(maxsize=24)

    def worker() -> None:
        while True:
            item = q.get()
            if item is None:
                return
            try:
                brain.handle(item)
            except Exception as e:
                brain_mod.emit(f"BRAIN_ERR {e}")

    th = threading.Thread(target=worker, name="go2-brain", daemon=True)
    th.start()
    return q, th


def attach_callback(brain: brain_mod.Brain, q: queue.Queue) -> None:
    def on_utterance(text: str) -> None:
        t0 = time.perf_counter()
        plan = brain_mod.fast_path(text)
        if plan is not None:
            try:
                brain.apply(plan, text, "fast", t0)
            except Exception as e:
                brain_mod.emit(f"BRAIN_ERR {e}")
            return
        try:
            q.put_nowait(text)
            brain_mod.emit(f"BRAIN_QUEUED {text}")
        except queue.Full:
            brain_mod.emit(f"BRAIN_DROP {text}")

    lv.ON_UTTERANCE = on_utterance


def _has_flag(argv: list[str], flag: str) -> bool:
    return any(a == flag or a.startswith(flag + "=") for a in argv)


def build_listen_argv(args: argparse.Namespace, rest: list[str]) -> list[str]:
    argv = list(rest)
    if args.mode == "real":
        if not _has_flag(argv, "--source"):
            argv.extend(["--source", "pc"])
        iface = args.iface or os.environ.get("GO2_NET_IFACE", "")
        if iface and not _has_flag(argv, "--iface"):
            argv.extend(["--iface", iface])
    elif not _has_flag(argv, "--source"):
        argv.extend(["--source", "pc"])
    if "--silence-ms" not in argv:
        argv.extend(["--silence-ms", "400"])
    if "--min-s" not in argv:
        argv.extend(["--min-s", "0.28"])
    if "--calibrate-s" not in argv:
        argv.extend(["--calibrate-s", "0.4"])
    return argv


def main(argv: list[str] | None = None) -> int:
    args, rest = parse_args(argv if argv is not None else sys.argv[1:])
    camera = args.camera or ("real" if args.mode == "real" else "sim")
    iface = args.iface or os.environ.get("GO2_NET_IFACE", "")
    brain = brain_mod.Brain(
        camera=camera,
        iface=iface,
        dry_run=args.dry_run,
        allow_llm=not args.no_llm,
    )
    brain_mod.emit(
        f"BRAIN_READY model={os.environ.get('DEEPSEEK_MODEL', brain_mod.DEFAULT_MODEL)} "
        f"llm={'on' if brain.client else 'off'} camera={camera} "
        f"iface={iface or '-'} jetson={os.environ.get('GO2_JETSON_HOST', '-')} "
        f"dry_run={args.dry_run} "
        f"remote={'on' if brain.remote else 'off'}"
    )
    if args.mode in ("sim", "real") and not args.no_llm:
        brain.warmup()
    if args.mode in ("sim", "real"):
        worker = ROOT / "scripts" / "start_yolo_worker.sh"
        if worker.is_file():
            try:
                subprocess.Popen(
                    ["bash", str(worker), "start"],
                    cwd=str(ROOT),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                brain_mod.emit("YOLO_WORKER starting on cuda:1 (if two GPUs)")
            except OSError as e:
                brain_mod.emit(f"YOLO_WORKER skip {e}")
            # 等 worker 加载完模型再开始听语音，避免首次找物时空等 15s。
            _wait_yolo_worker(timeout_s=12.0)
    if args.mode == "text" or args.text:
        text = args.text or "往前走一米"
        brain.handle(text)
        brain.close()
        return 0

    q, th = start_worker(brain)
    attach_callback(brain, q)
    old_argv = sys.argv
    try:
        sys.argv = ["listen_voice.py", *build_listen_argv(args, rest)]
        rc = lv.main()
    finally:
        sys.argv = old_argv
        try:
            q.put_nowait(None)
        except queue.Full:
            pass
        th.join(timeout=2)
        brain.close()
    return rc


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(0)
    except BrokenPipeError:
        raise SystemExit(0)
