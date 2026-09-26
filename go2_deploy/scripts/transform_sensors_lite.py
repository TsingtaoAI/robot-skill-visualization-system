#!/usr/bin/env python3
"""Minimal utlidar transform for Point-LIO — no transforms3d / tf_transformations / sensor_msgs_py.

Subscribes: /utlidar/cloud, /utlidar/imu
Publishes:  /utlidar/transformed_cloud, /utlidar/transformed_imu, /utlidar/transformed_raw_imu

Logic mirrors autonomy_stack transform_everything.py (L1 pitch offset + body filter box).
"""

from __future__ import annotations

import math
import os
import struct
from typing import List, Tuple

import numpy as np
import rclpy
import yaml
from geometry_msgs.msg import Vector3
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu, PointCloud2, PointField


def quat_from_euler(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return x, y, z, w


def quat_multiply(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def quat_to_rot_mat(w: float, x: float, y: float, z: float) -> np.ndarray:
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def read_xyz_points(msg: PointCloud2) -> np.ndarray:
    offs = {f.name: f.offset for f in msg.fields}
    if not all(k in offs for k in ("x", "y", "z")):
        return np.zeros((0, 3), dtype=np.float64)
    n = msg.width * max(msg.height, 1)
    step = msg.point_step
    data = bytes(msg.data)
    pts = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        base = i * step
        pts[i, 0] = struct.unpack_from("<f", data, base + offs["x"])[0]
        pts[i, 1] = struct.unpack_from("<f", data, base + offs["y"])[0]
        pts[i, 2] = struct.unpack_from("<f", data, base + offs["z"])[0]
    return pts


def make_xyz_cloud(header, points: np.ndarray) -> PointCloud2:
    msg = PointCloud2()
    msg.header = header
    msg.height = 1
    msg.width = int(points.shape[0])
    msg.is_dense = True
    msg.is_bigendian = False
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.point_step = 12
    msg.row_step = msg.point_step * msg.width
    buf = bytearray()
    for p in points:
        buf += struct.pack("<fff", float(p[0]), float(p[1]), float(p[2]))
    msg.data = bytes(buf)
    return msg


class SensorTransformer(Node):
    def __init__(self) -> None:
        super().__init__("sensor_transformer_lite")
        self.create_subscription(Imu, "/utlidar/imu", self.on_imu, 50)
        self.create_subscription(PointCloud2, "/utlidar/cloud", self.on_cloud, 50)
        self.imu_raw_pub = self.create_publisher(Imu, "/utlidar/transformed_raw_imu", 50)
        self.imu_pub = self.create_publisher(Imu, "/utlidar/transformed_imu", 50)
        self.cloud_pub = self.create_publisher(PointCloud2, "/utlidar/transformed_cloud", 50)

        self.time_stamp_offset = 0
        self.time_stamp_offset_set = False
        self.cam_offset = 0.046825

        calib = {
            "acc_bias_x": 0.0,
            "acc_bias_y": 0.0,
            "acc_bias_z": 0.0,
            "ang_bias_x": 0.0,
            "ang_bias_y": 0.0,
            "ang_bias_z": 0.0,
            "ang_z2x_proj": 0.15,
            "ang_z2y_proj": -0.28,
        }
        calib_path = os.path.expanduser("~/Desktop/imu_calib_data.yaml")
        try:
            with open(calib_path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f) or {}
            calib.update(loaded)
            self.get_logger().info(f"loaded {calib_path}")
        except Exception:
            self.get_logger().warn("imu_calib_data.yaml missing; using defaults")

        self.acc_bias = np.array(
            [calib["acc_bias_x"], calib["acc_bias_y"], calib["acc_bias_z"]], dtype=float
        )
        self.ang_bias = np.array(
            [calib["ang_bias_x"], calib["ang_bias_y"], calib["ang_bias_z"]], dtype=float
        )
        self.ang_z2x_proj = float(calib["ang_z2x_proj"])
        self.ang_z2y_proj = float(calib["ang_z2y_proj"])

        # Same pitch as autonomy_stack transform_everything (~164.8 deg).
        self.cloud_q = quat_from_euler(0.0, 2.8782025850555555, 0.0)  # xyzw
        self.imu_q = quat_from_euler(0.0, 2.8782025850555555, math.pi)
        self.cloud_R = quat_to_rot_mat(self.cloud_q[3], self.cloud_q[0], self.cloud_q[1], self.cloud_q[2])

        self.x_filter_min, self.x_filter_max = -0.7, -0.1
        self.y_filter_min, self.y_filter_max = -0.3, 0.3
        self.z_filter_min = -0.6 - self.cam_offset
        self.z_filter_max = 0.0 - self.cam_offset
        self.get_logger().info("lite transform_sensors ready")

    def in_box(self, p) -> bool:
        return (
            self.x_filter_min < p[0] < self.x_filter_max
            and self.y_filter_min < p[1] < self.y_filter_max
            and self.z_filter_min < p[2] < self.z_filter_max
        )

    def on_cloud(self, data: PointCloud2) -> None:
        if not self.time_stamp_offset_set:
            self.time_stamp_offset = (
                self.get_clock().now().nanoseconds - Time.from_msg(data.header.stamp).nanoseconds
            )
            self.time_stamp_offset_set = True

        pts = read_xyz_points(data)
        if pts.size == 0:
            return
        out = pts @ self.cloud_R.T
        out[:, 2] -= self.cam_offset
        keep = [i for i in range(out.shape[0]) if not self.in_box(out[i])]
        filtered = out[keep] if keep else out[:0]

        header = data.header
        header.frame_id = "body"
        header.stamp = Time(
            nanoseconds=Time.from_msg(data.header.stamp).nanoseconds + self.time_stamp_offset
        ).to_msg()
        self.cloud_pub.publish(make_xyz_cloud(header, filtered))

    def on_imu(self, data: Imu) -> None:
        rot = self.imu_q  # xyzw
        src_q = (data.orientation.x, data.orientation.y, data.orientation.z, data.orientation.w)
        tq = quat_multiply(rot, src_q)

        x, y, z = data.angular_velocity.x, -data.angular_velocity.y, -data.angular_velocity.z
        theta = 15.1 / 180.0 * math.pi
        x2 = math.cos(theta) * x - math.sin(theta) * z
        y2 = y
        z2 = math.sin(theta) * x + math.cos(theta) * z
        x2 = x2 - self.ang_bias[0] + self.ang_z2x_proj * z2
        y2 = y2 - self.ang_bias[1] + self.ang_z2y_proj * z2
        z2 = z2 - self.ang_bias[2]

        ax, ay, az = data.linear_acceleration.x, -data.linear_acceleration.y, -data.linear_acceleration.z
        ax2 = math.cos(theta) * ax - math.sin(theta) * az - self.acc_bias[0]
        ay2 = ay - self.acc_bias[1]
        az2 = math.sin(theta) * ax + math.cos(theta) * az - self.acc_bias[2]

        msg = Imu()
        msg.header.stamp = Time(
            nanoseconds=Time.from_msg(data.header.stamp).nanoseconds + self.time_stamp_offset
        ).to_msg()
        msg.header.frame_id = "body"
        msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = tq
        msg.angular_velocity = Vector3(x=x2, y=y2, z=z2)
        msg.linear_acceleration = Vector3(x=ax2, y=ay2, z=az2)
        self.imu_raw_pub.publish(msg)

        msg.orientation.x = msg.orientation.y = msg.orientation.z = 0.0
        msg.orientation.w = 1.0
        msg.linear_acceleration.x = msg.linear_acceleration.y = msg.linear_acceleration.z = 0.0
        self.imu_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SensorTransformer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
