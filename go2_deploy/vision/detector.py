"""Open-vocabulary detection with Ultralytics YOLO-World.

Default device is the secondary GPU (cuda:1) when two cards exist, so FunASR
can keep cuda:0. A long-lived worker (vision/yolo_worker.py) keeps weights hot.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence

import cv2
import numpy as np

YOLO_SOCK = os.environ.get("GO2_YOLO_SOCK", "/tmp/go2_yolo.sock")
YOLO_AUTH = os.environ.get("GO2_YOLO_AUTH", "go2-yolo-v1").encode("utf-8")


def pick_yolo_device() -> str:
    forced = (os.environ.get("GO2_YOLO_DEVICE") or "").strip()
    if forced:
        return forced
    try:
        import torch

        n = int(torch.cuda.device_count())
        if n >= 2:
            return "cuda:1"
        if n == 1:
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


@dataclass
class Detection:
    label: str
    confidence: float
    xyn: tuple[float, float]
    whn: tuple[float, float]
    xyxy: tuple[int, int, int, int]


def detections_from_dicts(rows: Sequence[dict]) -> List[Detection]:
    out: List[Detection] = []
    for row in rows:
        out.append(
            Detection(
                label=str(row.get("label") or ""),
                confidence=float(row.get("confidence") or 0.0),
                xyn=(float(row["xyn"][0]), float(row["xyn"][1])),
                whn=(float(row["whn"][0]), float(row["whn"][1])),
                xyxy=tuple(int(v) for v in row["xyxy"]),  # type: ignore[arg-type]
            )
        )
    out.sort(key=lambda d: d.confidence, reverse=True)
    return out


def detection_to_dict(det: Detection) -> dict:
    return {
        "label": det.label,
        "confidence": det.confidence,
        "xyn": list(det.xyn),
        "whn": list(det.whn),
        "xyxy": list(det.xyxy),
    }


class YoloWorldDetector:
    def __init__(
        self,
        weights: str,
        classes: Optional[Sequence[str]] = None,
        conf: float = 0.25,
        device: Optional[str] = None,
    ):
        os.environ.setdefault("YOLO_AUTOINSTALL", "0")
        from ultralytics import YOLO

        if not os.path.isfile(weights):
            raise FileNotFoundError(
                f"YOLO weights not found: {weights}\n"
                "Put yolov8x-worldv2.pt or yolov8s-worldv2.pt in vision/models/:\n"
                "  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8x-worldv2.pt"
            )
        self.device = device or pick_yolo_device()
        self.model = YOLO(weights)
        self.conf = conf
        self.classes: List[str] = []
        try:
            self.model.to(self.device)
        except Exception:
            pass
        print(f"[yolo] loaded device={self.device} weights={weights}", flush=True)
        if classes:
            self.set_classes(list(classes))

    def set_classes(self, classes: Sequence[str]) -> None:
        names = [str(c) for c in classes]
        if names == self.classes:
            return
        self.model.set_classes(names)
        self.classes = names

    def warmup(self) -> None:
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        self.detect(dummy, target=None)

    def detect(self, image_bgr: np.ndarray, target: Optional[str] = None) -> List[Detection]:
        if target and (not self.classes or self.classes[0].lower() != target.lower()):
            self.set_classes([target])
        kwargs = {"conf": self.conf, "verbose": False, "device": self.device}
        results = self.model.predict(image_bgr, **kwargs)
        out: List[Detection] = []
        if not results:
            return out
        result = results[0]
        names = result.names
        if result.boxes is None:
            return out
        h, w = image_bgr.shape[:2]
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else names[cls_id]
            if target and label.lower() != target.lower():
                continue
            conf = float(box.conf[0])
            x_n, y_n, wn, hn = [float(v) for v in box.xywhn[0].tolist()]
            x1 = int((x_n - wn / 2) * w)
            y1 = int((y_n - hn / 2) * h)
            x2 = int((x_n + wn / 2) * w)
            y2 = int((y_n + hn / 2) * h)
            out.append(
                Detection(
                    label=label,
                    confidence=conf,
                    xyn=(x_n, y_n),
                    whn=(wn, hn),
                    xyxy=(x1, y1, x2, y2),
                )
            )
        out.sort(key=lambda d: d.confidence, reverse=True)
        return out


class RemoteYoloClient:
    """Talk to vision/yolo_worker.py (weights stay on the secondary GPU)."""

    def __init__(self, sock: str = YOLO_SOCK, timeout_s: float = 8.0):
        self.sock = sock
        self.timeout_s = timeout_s
        self._conn = None

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _client(self):
        if self._conn is not None:
            return self._conn
        from multiprocessing.connection import Client

        self._conn = Client(self.sock, family="AF_UNIX", authkey=YOLO_AUTH)
        return self._conn

    def ping(self) -> bool:
        if not os.path.exists(self.sock):
            return False
        try:
            resp = self._rpc({"cmd": "ping"})
            return bool(resp.get("ok"))
        except Exception:
            self.close()
            return False

    def detect(self, image_bgr: np.ndarray, target: Optional[str] = None) -> List[Detection]:
        ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return []
        resp = self._rpc(
            {
                "cmd": "detect",
                "jpeg": buf.tobytes(),
                "target": target or "",
            }
        )
        if not resp.get("ok"):
            raise RuntimeError(str(resp.get("error") or "yolo worker detect failed"))
        return detections_from_dicts(resp.get("dets") or [])

    def _rpc(self, payload: dict) -> dict:
        conn = self._client()
        conn.send(payload)
        return conn.recv()


def make_detector(
    weights: str,
    classes: Optional[Sequence[str]] = None,
    conf: float = 0.25,
    device: Optional[str] = None,
    wait_worker_s: float = 15.0,
):
    remote = RemoteYoloClient()
    pid_file = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "voices",
        "yolo_worker.pid",
    )
    # 只有 worker 进程确实活着（pid 可查）时才值得长等；
    # 残留 pid 文件 / 残留 socket 不触发 15s 空等，直接 0.4s 后本地加载。
    pid_alive = False
    if os.path.isfile(pid_file):
        try:
            with open(pid_file) as f:
                pid = int(f.read().strip())
            pid_alive = os.path.exists(f"/proc/{pid}")
        except (ValueError, OSError):
            pid_alive = False
    expect = pid_alive or os.path.exists(YOLO_SOCK)
    deadline = time.time() + (wait_worker_s if expect else 0.4)
    while time.time() < deadline:
        if remote.ping():
            print("[yolo] using resident worker on secondary GPU", flush=True)
            return remote
        time.sleep(0.25)
    remote.close()
    print("[yolo] worker not ready; loading locally on secondary GPU", flush=True)
    return YoloWorldDetector(weights, classes=classes, conf=conf, device=device)


def draw_detections(
    image_bgr: np.ndarray,
    detections: Sequence[Detection],
    bearing_rad: Optional[float] = None,
) -> np.ndarray:
    vis = image_bgr.copy()
    h, w = vis.shape[:2]
    cv2.line(vis, (w // 2, 0), (w // 2, h), (80, 80, 80), 1)
    for d in detections:
        x1, y1, x2, y2 = d.xyxy
        cv2.rectangle(vis, (x1, y1), (x2, y2), (40, 200, 40), 2)
        tag = f"{d.label} {d.confidence:.2f}"
        cv2.putText(
            vis, tag, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 200, 40), 2
        )
        cx = int(d.xyn[0] * w)
        cy = int(d.xyn[1] * h)
        cv2.circle(vis, (cx, cy), 4, (0, 165, 255), -1)
        cv2.arrowedLine(vis, (w // 2, h // 2), (cx, cy), (0, 165, 255), 2, tipLength=0.15)
    if bearing_rad is not None:
        cv2.putText(
            vis,
            f"bearing={bearing_rad * 180.0 / math.pi:+.1f} deg",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 200, 255),
            2,
        )
    return vis
