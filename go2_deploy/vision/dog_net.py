"""Detect the PC↔Go2 link: wired 192.168.123.x or WiFi 192.168.1.101."""

from __future__ import annotations

import os
import socket
import subprocess
from typing import Optional


WIRED_JETSON = "192.168.123.18"
WIFI_JETSON = "192.168.1.101"
DOG_SUBNET_PREFIX = "192.168.123."


def _ping(host: str, timeout_s: float = 0.8) -> bool:
    try:
        r = subprocess.run(
            ["ping", "-c", "1", "-W", str(max(1, int(timeout_s))), host],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout_s + 0.5,
            check=False,
        )
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def local_dog_iface() -> str:
    env = os.environ.get("GO2_NET_IFACE", "").strip()
    if env:
        return env
    try:
        out = subprocess.check_output(["ip", "-4", "-o", "addr", "show"], text=True)
    except (OSError, subprocess.CalledProcessError):
        return ""
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        name, cidr = parts[1], parts[3]
        ip = cidr.split("/", 1)[0]
        if ip.startswith(DOG_SUBNET_PREFIX) and name != "lo":
            return name
    return ""


def jetson_host() -> str:
    env = os.environ.get("GO2_JETSON_HOST", "").strip()
    if env:
        return env
    if _ping(WIRED_JETSON):
        return WIRED_JETSON
    if _ping(WIFI_JETSON):
        return WIFI_JETSON
    iface = local_dog_iface()
    if iface:
        return WIRED_JETSON
    return WIFI_JETSON


def jetson_user() -> str:
    return os.environ.get("GO2_JETSON_USER", "unitree").strip() or "unitree"


def ssh_base_cmd(host: Optional[str] = None, *, multiplex: bool = True) -> list[str]:
    host = host or jetson_host()
    user = jetson_user()
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "ServerAliveInterval=5",
        "-o",
        "ServerAliveCountMax=2",
    ]
    mux = "/tmp/go2_ssh_mux/ctrl"
    # Camera JPEG must NOT share ControlMaster: one TCP pipe + video stalls
    # agent send / result pull (dog turns once then freezes).
    if multiplex and os.path.exists(mux):
        cmd.extend(["-o", f"ControlPath={mux}"])
    else:
        cmd.extend(["-o", "ControlMaster=no", "-o", "ControlPath=none"])
    cmd.append(f"{user}@{host}")
    return cmd


def reachable(host: Optional[str] = None) -> bool:
    host = host or jetson_host()
    try:
        socket.create_connection((host, 22), timeout=2.0).close()
        return True
    except OSError:
        return _ping(host)
