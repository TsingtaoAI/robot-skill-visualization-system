"""Read-only ROS subscriber with one latest cloud and bounded request/replies.

ROS is imported only by main. No sensor files, publishers, services or commands.
Raw clouds stay in utlidar_lidar; no guessed extrinsic or history accumulation.
"""
import argparse
import collections
import math
import os
from pathlib import Path
import select
import signal
import sys
import time
import uuid

from .protocol import MAX_POINTS, MAX_REQUEST, SOURCES, encode, parse_request

MAX_INPUT_POINTS = 200000
MAX_INPUT_BYTES = 8000000


class LatestCloud:
    """No pending-message queue or persistent accumulation."""
    def __init__(self, boot_id, stream_id=None, clock=time.monotonic, source='raw'):
        if source not in SOURCES:
            raise ValueError('Unknown lidar source')
        self.source = source
        self.topic = SOURCES[source]['topic']
        self.frame_id = SOURCES[source]['frame_id']
        self.boot_id = boot_id
        self.stream_id = stream_id or str(uuid.uuid4())
        self.clock = clock
        self.seq = 0
        self.last_stamp = None
        self.latest = None
        self.receipts = collections.deque(maxlen=32)
        self.dropped = 0

    def accept(self, message):
        """Check metadata before invoking the existing pure XYZ parser."""
        received = self.clock()
        try:
            if message.header.frame_id != self.frame_id:
                raise ValueError('Unexpected source frame')
            sec, ns = message.header.stamp.sec, message.header.stamp.nanosec
            if type(sec) is not int or type(ns) is not int or sec < 0 or not 0 <= ns < 1000000000:
                raise ValueError('Invalid source stamp')
            stamp = sec + ns * 1e-9
            if not math.isfinite(stamp) or stamp <= 0 or (self.last_stamp is not None and stamp <= self.last_stamp):
                # A changed sensor epoch must not retain a previous frame.
                self.latest = None
                raise ValueError('Source time regression')
            width, height = message.width, message.height
            step, row = message.point_step, message.row_step
            if (any(type(x) is not int for x in (width, height, step, row))
                    or not 1 <= width * height <= MAX_INPUT_POINTS or not 1 <= height <= 1024
                    or not 1 <= width <= MAX_INPUT_POINTS or not 12 <= step <= 256
                    or row < width * step or row * height > MAX_INPUT_BYTES
                    or len(message.data) != row * height):
                raise ValueError('Invalid cloud dimensions')
            fields = [field for field in message.fields if field.name in ('x', 'y', 'z')]
            if (len(fields) != 3 or {field.name for field in fields} != {'x', 'y', 'z'}
                    or any(field.datatype != 7 or field.count != 1 or type(field.offset) is not int
                           or not 0 <= field.offset <= step - 4 for field in fields)):
                raise ValueError('Invalid XYZ layout')
            from sec_slam2d.geometry import xyz
            import numpy as np
            points = xyz(message)
            if not len(points):
                raise ValueError('Empty cloud')
            sampled = len(points) > MAX_POINTS
            if sampled:
                points = points[np.linspace(0, len(points) - 1, MAX_POINTS, dtype=int)]
            body = points.astype('<f4', copy=False).tobytes()
        except (AttributeError, TypeError, ValueError, OverflowError):
            self.dropped += 1
            return False
        self.seq += 1
        self.last_stamp = stamp
        self.receipts.append(received)
        self.latest = (self.seq, stamp, received, len(points), width * height, sampled, body)
        return True

    def rate(self):
        if len(self.receipts) < 2:
            return 0.
        elapsed = self.receipts[-1] - self.receipts[0]
        return min(1000., (len(self.receipts) - 1) / elapsed) if elapsed > 0 else 0.

    def reply(self, request, began, wait_expired=False):
        now = self.clock()
        common = dict(protocol=1, request_id=request['request_id'], stream_id=self.stream_id,
                      boot_id=self.boot_id, frame_id=self.frame_id, topic=self.topic, source_hz=self.rate(),
                      response_time_s=max(0., now - began))
        current = self.latest
        if current is not None and current[0] > request['after'] and 0 <= now - current[2] < .5:
            seq, stamp, received, count, original_count, sampled, body = current
            return encode(dict(common, kind='frame', seq=seq, stamp=stamp, points=count,
                               source_points=original_count, source_age_s=now - received, sampled=sampled), body)
        if wait_expired:
            return encode(dict(common, kind='waiting', seq=self.seq, stamp=None, points=0,
                               source_points=0, source_age_s=None, sampled=False))
        return None


def write_packet(fd, data, timeout=1., stopped=lambda: False):
    deadline = time.monotonic() + timeout
    view = memoryview(data)
    while view:
        if stopped():
            raise InterruptedError('Lidar source stopped')
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError('Lidar output blocked')
        if not select.select([], [fd], [], min(left, .1))[1]:
            continue
        try:
            count = os.write(fd, view)
        except BlockingIOError:
            continue
        if count <= 0:
            raise BrokenPipeError('Lidar output closed')
        view = view[count:]


def duration_value(raw):
    value = float(raw)
    if not math.isfinite(value) or not .1 <= value <= 1200:
        raise argparse.ArgumentTypeError('duration must be 0.1–1200 seconds')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=duration_value, default=1200.)
    parser.add_argument('--source', choices=tuple(SOURCES), default='raw')
    args = parser.parse_args(argv)
    # Reserve binary stdout before ROS can write its diagnostics.
    output = os.dup(sys.stdout.fileno())
    os.set_blocking(output, False)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    node = None
    ros = None
    stopped = [False]
    try:
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import PointCloud2
        ros = rclpy
        rclpy.init(args=[])
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(signum, lambda *_: stopped.__setitem__(0, True))
        node = rclpy.create_node('sec_native_lidar_display', enable_rosout=False,
                                start_parameter_services=False)
        source = LatestCloud(Path('/proc/sys/kernel/random/boot_id').read_text().strip(), source=args.source)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        subscription = node.create_subscription(PointCloud2, source.topic, source.accept, qos)
        input_fd = sys.stdin.fileno()
        os.set_blocking(input_fd, False)
        received = bytearray()
        pending = None
        began = last_request = time.monotonic()
        while not stopped[0] and time.monotonic() - began < args.duration:
            now = time.monotonic()
            if now - last_request >= 10:
                break
            if select.select([input_fd], [], [], 0)[0]:
                chunk = os.read(input_fd, MAX_REQUEST + 1)
                if not chunk:
                    break
                received.extend(chunk)
                if len(received) > MAX_REQUEST:
                    raise ValueError('Lidar request too large or pipelined')
                if b'\n' in received:
                    line, extra = received.split(b'\n', 1)
                    if extra or pending is not None:
                        raise ValueError('Only one lidar request may be in flight')
                    request = parse_request(bytes(line))
                    last_request = time.monotonic()
                    pending = (request, last_request)
                    received.clear()
            rclpy.spin_once(node, timeout_sec=.005)
            if pending is not None:
                request, start = pending
                packet = source.reply(request, start, wait_expired=time.monotonic() - start >= 1.2)
                if packet is not None:
                    write_packet(output, packet, stopped=lambda: stopped[0])
                    pending = None
    except (BrokenPipeError, ConnectionResetError, InterruptedError):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if ros is not None and ros.ok():
            ros.shutdown()
        os.close(output)


if __name__ == '__main__':
    main()
