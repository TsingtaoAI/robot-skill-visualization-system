#!/usr/bin/env python3
"""Keep YOLO-World loaded on the secondary GPU (cuda:1).

FunASR stays on cuda:0. find_and_go.py talks to this process over a Unix socket
so each "找椅子" does not reload weights.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision.detector import (  # noqa: E402
    YOLO_AUTH,
    YOLO_SOCK,
    YoloWorldDetector,
    detection_to_dict,
    pick_yolo_device,
)

DEFAULT_WEIGHTS = ROOT / "vision" / "models" / "yolov8x-worldv2.pt"
FALLBACK_WEIGHTS = ROOT / "vision" / "models" / "yolov8s-worldv2.pt"


def resolve_weights(path: str | None) -> str:
    if path:
        return path
    if DEFAULT_WEIGHTS.is_file() and DEFAULT_WEIGHTS.stat().st_size > 50_000_000:
        return str(DEFAULT_WEIGHTS)
    if FALLBACK_WEIGHTS.is_file():
        return str(FALLBACK_WEIGHTS)
    return str(DEFAULT_WEIGHTS)


def serve(args: argparse.Namespace) -> int:
    os.environ.setdefault("YOLO_AUTOINSTALL", "0")
    from multiprocessing.connection import Listener

    weights = resolve_weights(args.weights)
    device = args.device or pick_yolo_device()
    detector = YoloWorldDetector(weights, classes=["object"], conf=args.conf, device=device)
    t0 = time.perf_counter()
    detector.warmup()
    print(
        f"[yolo-worker] ready device={device} warmup_ms={(time.perf_counter() - t0) * 1000:.0f}",
        flush=True,
    )

    sock = args.sock
    if os.path.exists(sock):
        os.unlink(sock)
    listener = Listener(sock, family="AF_UNIX", authkey=YOLO_AUTH)
    print(f"[yolo-worker] listen {sock}", flush=True)
    try:
        while True:
            conn = listener.accept()
            try:
                while True:
                    req = conn.recv()
                    cmd = str((req or {}).get("cmd") or "")
                    if cmd == "ping":
                        conn.send({"ok": True, "device": device})
                        continue
                    if cmd == "detect":
                        jpeg = req.get("jpeg") or b""
                        target = str(req.get("target") or "") or None
                        arr = np.frombuffer(jpeg, dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if frame is None:
                            conn.send({"ok": False, "error": "bad jpeg"})
                            continue
                        t1 = time.perf_counter()
                        dets = detector.detect(frame, target=target)
                        conn.send(
                            {
                                "ok": True,
                                "device": device,
                                "ms": (time.perf_counter() - t1) * 1000.0,
                                "dets": [detection_to_dict(d) for d in dets],
                            }
                        )
                        continue
                    conn.send({"ok": False, "error": f"unknown cmd {cmd}"})
            except (EOFError, ConnectionResetError, BrokenPipeError):
                pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
    finally:
        listener.close()
        if os.path.exists(sock):
            os.unlink(sock)
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Resident YOLO-World worker on secondary GPU")
    p.add_argument("--weights", default=None)
    p.add_argument("--device", default="", help="default: cuda:1 if two GPUs")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--sock", default=YOLO_SOCK)
    return p.parse_args()


if __name__ == "__main__":
    raise SystemExit(serve(parse_args()))
