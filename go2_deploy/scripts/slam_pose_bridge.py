#!/usr/bin/env python3
"""Bridge Point-LIO /state_estimation → /tmp/go2_slam_pose.json for go2_deploy nav.

NavSensors (prefer_slam_pose) reads one-line JSON each control tick:
  {"t": <unix_s>, "x": ..., "y": ..., "z": ..., "yaw": ...}

Usage (on Jetson, after Point-LIO is publishing):
  source /opt/ros/foxy/setup.bash
  source ~/autonomy_stack_go2/install/setup.bash   # if built there
  python3 slam_pose_bridge.py
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry


def yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    # ROS quaternion is xyzw
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


class SlamPoseBridge(Node):
    def __init__(self, topic: str, out_path: Path) -> None:
        super().__init__("go2_slam_pose_bridge")
        self._out = out_path
        self._count = 0
        self.create_subscription(Odometry, topic, self._on_odom, 20)
        self.get_logger().info(f"bridging {topic} → {out_path}")

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = yaw_from_quat(q.x, q.y, q.z, q.w)
        # Wall clock so go2_deploy age check works without ROS time sync.
        t = time.time()
        line = (
            f'{{"t":{t:.6f},"x":{p.x:.6f},"y":{p.y:.6f},'
            f'"z":{p.z:.6f},"yaw":{yaw:.6f}}}\n'
        )
        tmp = self._out.with_suffix(".json.tmp")
        tmp.write_text(line, encoding="utf-8")
        tmp.replace(self._out)
        self._count += 1
        if self._count % 50 == 1:
            self.get_logger().info(
                f"pose x={p.x:.2f} y={p.y:.2f} yaw={yaw:.2f} n={self._count}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default="/state_estimation")
    ap.add_argument("--out", default="/tmp/go2_slam_pose.json")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    node = SlamPoseBridge(args.topic, out)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
