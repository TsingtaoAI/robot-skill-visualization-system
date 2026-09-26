"""Camera frame sources: real Go2 VideoClient, sim JPEG dump, or still image."""

from __future__ import annotations

import os
import select
import struct
import subprocess
import sys
from abc import ABC, abstractmethod
from typing import Optional

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from vision.dog_net import jetson_host, local_dog_iface, ssh_base_cmd  # noqa: E402


class CameraSource(ABC):
    @abstractmethod
    def read(self) -> Optional[np.ndarray]:
        """Return BGR uint8 image or None."""

    def discard_queued(self) -> int:
        """Drop already-buffered frames. Next read() is a live capture. Default: none."""
        return 0

    def close(self) -> None:
        pass


class FileCamera(CameraSource):
    """Newest JPEG from sim RGB bridge (`/tmp/go2_cam_rgb.jpg`)."""

    def __init__(self, path: str = "/tmp/go2_cam_rgb.jpg"):
        self.path = path
        self._mtime = 0.0

    def read(self) -> Optional[np.ndarray]:
        if not os.path.isfile(self.path):
            return None
        try:
            mtime = os.path.getmtime(self.path)
            img = cv2.imread(self.path)
            if img is None:
                return None
            self._mtime = mtime
            return img
        except OSError:
            return None


class ImageFileCamera(CameraSource):
    def __init__(self, path: str):
        self.path = path
        self._img = cv2.imread(path)
        if self._img is None:
            raise FileNotFoundError(f"cannot read image: {path}")

    def read(self) -> Optional[np.ndarray]:
        return self._img.copy()


class Go2JetsonCamera(CameraSource):
    """Pull front-camera JPEGs from Jetson `go2_cam_dump` over SSH.

    Videohub lives on the dog's internal DDS (Jetson eth0 ↔ 192.168.123.161).
    The PC only needs SSH to the Jetson (wired .18 or WiFi .101).
    """

    def __init__(self, host: str = "", iface: str = "eth0"):
        self.host = host or jetson_host()
        self.iface = iface or "eth0"
        self._proc: Optional[subprocess.Popen] = None
        self._fails = 0
        self._start()

    def _start(self) -> None:
        remote = (
            "bash --norc --noprofile -c "
            f"'test -x $HOME/go2_deploy/build/go2_cam_dump && "
            f"exec $HOME/go2_deploy/build/go2_cam_dump {self.iface}'"
        )
        cmd = ssh_base_cmd(self.host, multiplex=False) + ["-n", remote]
        print(f"[camera] jetson dump {self.host} iface={self.iface}", flush=True)
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        if self._proc.stdout is None:
            raise RuntimeError("go2_cam_dump SSH 没有 stdout")

        def _pump() -> None:
            if self._proc is None or self._proc.stderr is None:
                return
            for raw in self._proc.stderr:
                line = raw.decode("utf-8", "replace").rstrip()
                if line:
                    print("[camera] " + line, flush=True)

        import threading

        threading.Thread(target=_pump, daemon=True).start()

    def _read_exact(self, n: int) -> Optional[bytes]:
        if self._proc is None or self._proc.stdout is None:
            return None
        buf = bytearray()
        while len(buf) < n:
            chunk = self._proc.stdout.read(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def read(self) -> Optional[np.ndarray]:
        if self._proc is None or self._proc.poll() is not None:
            err = ""
            if self._proc is not None and self._proc.returncode:
                err = f" exit={self._proc.returncode}"
            raise RuntimeError(
                "狗载相机进程已退出。"
                "请确认 Jetson 已编译 go2_cam_dump，且 SSH 通。"
                + err
            )
        hdr = self._read_exact(4)
        if not hdr:
            self._fails += 1
            return None
        (nbytes,) = struct.unpack("<I", hdr)
        if nbytes < 32 or nbytes > 8_000_000:
            self._fails += 1
            print(f"[camera] bad jpeg size {nbytes}", flush=True)
            return None
        data = self._read_exact(nbytes)
        if not data:
            self._fails += 1
            return None
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            self._fails += 1
            print("[camera] jpeg decode failed", flush=True)
            return None
        self._fails = 0
        return img

    def discard_queued(self) -> int:
        """Throw away JPEGs already sitting in the SSH pipe (stale headings / motion)."""
        if self._proc is None or self._proc.stdout is None:
            return 0
        n = 0
        while n < 80:
            ready, _, _ = select.select([self._proc.stdout], [], [], 0)
            if not ready:
                break
            if self.read() is None:
                break
            n += 1
        return n

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


class Go2InnerCamera(CameraSource):
    def __init__(self, domain_id: int = 0, interface: str = ""):
        try:
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize
            from unitree_sdk2py.go2.video.video_client import VideoClient
        except ImportError as e:
            raise ImportError(
                "unitree_sdk2py not installed. For real robot: "
                "pip install -e ~/unitree_sdk2_python (and cyclonedds==0.10.2)"
            ) from e

        if interface:
            ChannelFactoryInitialize(domain_id, interface)
        else:
            ChannelFactoryInitialize(domain_id)
        self.client = VideoClient()
        self.client.SetTimeout(3.0)
        self.client.Init()
        self._fails = 0

    def read(self) -> Optional[np.ndarray]:
        code, data = self.client.GetImageSample()
        if code != 0 or not data:
            self._fails += 1
            if self._fails in (1, 5, 20) or self._fails % 40 == 0:
                print(
                    f"[camera] GetImageSample code={code} empty={not data} fail={self._fails}",
                    flush=True,
                )
            return None
        self._fails = 0
        if isinstance(data, list):
            data = bytes(data)
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    def discard_queued(self) -> int:
        n = 0
        for _ in range(4):
            if self.read() is None:
                break
            n += 1
        return n


def make_camera(mode: str, **kwargs) -> CameraSource:
    mode = mode.lower()
    if mode in ("sim", "file", "jpeg"):
        return FileCamera(kwargs.get("path", "/tmp/go2_cam_rgb.jpg"))
    if mode in ("real", "inner", "go2"):
        iface = str(kwargs.get("interface", "") or local_dog_iface())
        host = str(kwargs.get("host", "") or os.environ.get("GO2_JETSON_HOST", "") or jetson_host())
        prefer_local = str(kwargs.get("backend", os.environ.get("GO2_CAM_BACKEND", "auto"))).lower()
        if prefer_local in ("sdk", "local", "pc"):
            return Go2InnerCamera(
                domain_id=int(kwargs.get("domain_id", 0)),
                interface=iface,
            )
        try:
            return Go2JetsonCamera(host=host, iface=str(kwargs.get("jetson_iface", "eth0")))
        except Exception as e:
            print(f"[camera] jetson dump 失败 ({e})，改试电脑 VideoClient", flush=True)
            if not iface:
                raise RuntimeError(
                    "真机相机需要：电脑网线接到狗（192.168.123.x）或 SSH 到 Jetson。"
                    f" jetson={host} 错误={e}"
                ) from e
            return Go2InnerCamera(
                domain_id=int(kwargs.get("domain_id", 0)),
                interface=iface,
            )
    if mode in ("image", "still"):
        return ImageFileCamera(kwargs["path"])
    raise ValueError(f"unknown camera mode: {mode}")


def detect_blur(image: np.ndarray, threshold: float) -> tuple[float, bool]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return laplacian_var, laplacian_var < threshold
