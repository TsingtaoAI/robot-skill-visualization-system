"""2D lidar hits from agent bridge → approach goal along camera bearing."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

DEFAULT_BRIDGE = "/tmp/go2_lidar_bridge.json"


@dataclass
class LidarBridge:
    x: float
    y: float
    yaw: float
    hits: List[Tuple[float, float]]
    lidar_range: float = 4.5
    robot_clear: float = 0.22
    pose_valid: bool = False
    lidar_valid: bool = False
    t: float = 0.0


@dataclass
class ApproachGoal:
    yaw_delta: float
    dx: float
    goal_x: float
    goal_y: float
    hit_dist: float
    reason: str


def load_bridge(path: str = DEFAULT_BRIDGE, max_age_s: float = 2.0) -> Optional[LidarBridge]:
    if not os.path.isfile(path):
        return None
    try:
        age = time.time() - os.path.getmtime(path)
        if age > max_age_s:
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None

    hits = []
    for p in data.get("hits") or []:
        if len(p) >= 2:
            hits.append((float(p[0]), float(p[1])))
    return LidarBridge(
        x=float(data.get("x", 0.0)),
        y=float(data.get("y", 0.0)),
        yaw=float(data.get("yaw", 0.0)),
        hits=hits,
        lidar_range=float(data.get("lidar_range", 4.5)),
        robot_clear=float(data.get("robot_clear", 0.22)),
        pose_valid=bool(data.get("pose_valid", False)),
        lidar_valid=bool(data.get("lidar_valid", False)),
        t=float(data.get("t", 0.0)),
    )


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def nearest_hit_along_bearing(
    bridge: LidarBridge,
    bearing_cam: float,
    bin_half_width: float = math.radians(7.5),
) -> float:
    if not bridge.hits:
        return bridge.lidar_range
    target_yaw = bridge.yaw - bearing_cam
    best = bridge.lidar_range
    sx, sy = bridge.x, bridge.y
    for hx, hy in bridge.hits:
        dx = hx - sx
        dy = hy - sy
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            continue
        ang = math.atan2(dy, dx)
        if abs(_wrap_pi(ang - target_yaw)) <= bin_half_width:
            best = min(best, dist)
    return best


def pick_approach_goal(
    bearing_cam: float,
    bridge: Optional[LidarBridge],
    standoff: float = 0.55,
    min_dx: float = 0.25,
    max_dx: float = 3.5,
    fallback_dx: float = 1.0,
) -> ApproachGoal:
    yaw_delta = -float(bearing_cam)

    if bridge is None or not bridge.pose_valid:
        return ApproachGoal(
            yaw_delta=yaw_delta,
            dx=fallback_dx,
            goal_x=0.0,
            goal_y=0.0,
            hit_dist=float("nan"),
            reason="no_pose_bridge→fallback_dx",
        )

    if not bridge.lidar_valid or not bridge.hits:
        dx = fallback_dx
        gx = bridge.x + math.cos(bridge.yaw + yaw_delta) * dx
        gy = bridge.y + math.sin(bridge.yaw + yaw_delta) * dx
        return ApproachGoal(
            yaw_delta=yaw_delta,
            dx=dx,
            goal_x=gx,
            goal_y=gy,
            hit_dist=bridge.lidar_range,
            reason="no_lidar_hits→fallback_dx",
        )

    hit_dist = nearest_hit_along_bearing(bridge, bearing_cam)
    clear = max(bridge.robot_clear, standoff)
    dx = hit_dist - clear
    if dx < min_dx:
        dx = min_dx if hit_dist > clear + 0.05 else 0.0
    dx = min(max_dx, max(0.0, dx))

    world_yaw = bridge.yaw + yaw_delta
    gx = bridge.x + math.cos(world_yaw) * dx
    gy = bridge.y + math.sin(world_yaw) * dx
    return ApproachGoal(
        yaw_delta=yaw_delta,
        dx=dx,
        goal_x=gx,
        goal_y=gy,
        hit_dist=hit_dist,
        reason=f"lidar_hit={hit_dist:.2f}m standoff={clear:.2f}",
    )
