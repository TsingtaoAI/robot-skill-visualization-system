"""Best-effort, read-only map display. Never supplies navigation evidence.

The mapper offers immutable list references; a bounded latest-only mailbox
does geometry and disk work off the ROS loop. No interpolation or scan replay.
"""
import json
import math
from pathlib import Path
import threading
import time


def display_packet(sample, session_id, map_id, boot_id):
    source = sample.get('source_stamp')
    tf = sample.get('map_to_odom')
    tf_stamp = sample.get('map_tf_stamp')
    cloud_age = sample.get('cloud_age_s')
    finite = lambda x: type(x) in (int, float) and math.isfinite(x)
    valid = (finite(source) and finite(tf_stamp) and abs(source-tf_stamp) <= 1.5
             and finite(cloud_age) and cloud_age >= 0
             and tf is not None and len(tf) == 3 and all(map(finite, tf))
             and sample.get('state') != 'stopped')
    pose = sample.get('map_pose') if valid else None
    if pose is not None and (len(pose) != 3 or not all(map(finite, pose))):pose = None
    scan = sample.get('scan') or {}
    scan_stamp = scan.get('stamp')
    scan_age = (cloud_age + max(0., source-scan_stamp)
                if valid and finite(scan_stamp) and scan_stamp <= source+.05 else None)
    xy = []
    if scan_age is not None and scan_age <= 1.5:
        c, s = math.cos(tf[2]), math.sin(tf[2])
        # world_xy is odometry at the scan's own acquisition pose, not today's
        # body pose. Applying map->odom once keeps this separate from scoring.
        points = scan.get('world_xy') or []
        stride = max(1, math.ceil(len(points)/720))
        for x, y in points[::stride]:
            if finite(x) and finite(y):
                xy.append([round(tf[0]+c*x-s*y, 4), round(tf[1]+s*x+c*y, 4)])
    return dict(schema=1, session_id=session_id, map_id=map_id, boot_id=boot_id,
                wall_time=sample.get('wall_time'), source_stamp=source,
                scan_stamp=scan_stamp, pose=pose, xy=xy,
                pose_age_s=cloud_age if pose is not None else None,
                scan_age_s=scan_age)


class SourceProgress:
    """Repeated packets and source clock rollback cannot refresh evidence."""
    def __init__(self):
        self.seen = {}

    def apply(self, packet, now):
        for stamp_key, age_key, data_key, empty in (
                ('source_stamp', 'pose_age_s', 'pose', None),
                ('scan_stamp', 'scan_age_s', 'xy', [])):
            stamp, age = packet.get(stamp_key), packet.get(age_key)
            if age is None:continue
            previous = self.seen.get(stamp_key)
            if previous is None or stamp > previous[0]:
                self.seen[stamp_key] = (stamp, now-age)
            elif stamp < previous[0]:
                packet[age_key], packet[data_key] = None, empty
                continue
            packet[age_key] = max(age, now-self.seen[stamp_key][1])
            if packet[age_key] > 1.5:packet[data_key] = empty
        return packet


class DisplayPublisher:
    def __init__(self, root, map_id):
        self.root, self.map_id = Path(root), map_id
        self.latest = None
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, name='sec-display-file', daemon=True)
        self.thread.start()

    def offer(self, state):
        # All selected lists/dicts are replaced, never mutated by the mapper.
        sample = {key: state.get(key) for key in (
            'state', 'wall_time', 'source_stamp', 'map_to_odom', 'map_tf_stamp',
            'cloud_age_s', 'map_pose', 'scan')}
        sample['_offered_monotonic'] = time.monotonic()
        with self.lock:self.latest = sample

    def run(self):
        try:boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        except OSError:return  # Display failure cannot stop localization.
        progress = SourceProgress()
        while not self.stop.wait(.1):
            with self.lock:sample, self.latest = self.latest, None
            if sample is None:continue
            try:
                packet = display_packet(sample, self.root.name, self.map_id, boot)
                progress.apply(packet, sample['_offered_monotonic'])
                tmp = self.root/'navigation_display.tmp'
                tmp.write_text(json.dumps(packet, separators=(',', ':'), allow_nan=False))
                tmp.replace(self.root/'navigation_display.json')
            except Exception:
                # Retained file keeps its original source timestamp and expires.
                continue

    def close(self):
        self.stop.set()
        self.thread.join(timeout=.3)
