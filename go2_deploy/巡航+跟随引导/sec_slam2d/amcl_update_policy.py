"""Motion-triggered AMCL updates with bounded stationary observation refresh.

Nav2 Foxy normally updates on odometry thresholds and republishes TF on scans.
The no-motion service is an explicit observation update, not a heartbeat.
All wall deadlines use monotonic time; sensor stamps are never rewritten.
"""
from collections import deque
import math

POLICY = 'motion_triggered_stationary_refresh_v1'
SENSOR_TIMEOUT = 1.5
RESPONSE_TIMEOUT = 1.5
STATIONARY_REFRESH = 2.
MAX_ESTIMATE_AGE = 4.


def _valid(values):
    return all(type(v) in (int, float) and math.isfinite(v) for v in values)


def _delta(a, b):
    return (abs(a[0]-b[0]), abs(a[1]-b[1]),
            abs(math.atan2(math.sin(a[2]-b[2]), math.cos(a[2]-b[2]))))


class AmclUpdatePolicy:
    def __init__(self, update_min_d=.05, update_min_a=.05):
        self.update_min_d, self.update_min_a = update_min_d, update_min_a
        self.scans = deque(maxlen=256)
        self.scan_stamp = self.scan_time = None
        self.tf_stamp = self.tf_time = None
        self.pose_stamp = self.pose_time = self.pose_odom = None
        self.wait_since = None
        self.request_time = self.request_stamp = None
        self.requests = 0
        self.error = None

    def observe_scan(self, stamp, odom, now):
        if len(odom) != 3 or not _valid([stamp, now, *odom]) or stamp < 0:
            return False
        if self.scan_stamp is not None and stamp <= self.scan_stamp:
            if stamp < self.scan_stamp:
                self.error = '定位雷达时间戳倒退'
            return False
        self.scan_stamp, self.scan_time = stamp, now
        self.scans.append((stamp, tuple(odom), now))
        if self.pose_odom is not None:
            dx, dy, da = _delta(odom, self.pose_odom)
            # Same component thresholds as the installed Foxy AMCL config.
            if dx > self.update_min_d or dy > self.update_min_d or da > self.update_min_a:
                if self.wait_since is None:
                    self.wait_since = now
        return True

    def observe_tf(self, stamp, now):
        if not _valid([stamp, now]):
            return
        if self.tf_stamp is None or stamp > self.tf_stamp:
            self.tf_stamp, self.tf_time = stamp, now

    def observe_pose(self, stamp, now):
        if not _valid([stamp, now]):
            return False
        if self.pose_stamp is not None and stamp <= self.pose_stamp:
            return False
        # Bind an estimate to the odometry of its actual scan, not the newest
        # callback's odometry. Delayed/unmatched poses cannot refresh validity.
        observed = next((v for v in reversed(self.scans) if abs(v[0]-stamp) < 1e-6), None)
        if observed is None or now-observed[2] > SENSOR_TIMEOUT:
            return False
        self.pose_stamp, self.pose_time, self.pose_odom = stamp, now, observed[1]
        self.wait_since = None
        for _, odom, received in self.scans:
            if received < observed[2]:
                continue
            dx, dy, da = _delta(odom, self.pose_odom)
            if dx > self.update_min_d or dy > self.update_min_d or da > self.update_min_a:
                self.wait_since = received
                break
        return True

    def stationary(self):
        if not self.scans:
            return False
        latest = self.scans[-1]
        older = next((v for v in reversed(self.scans) if latest[2]-v[2] >= .4), None)
        if older is None or latest[2]-older[2] > .8:
            return False
        # Check the whole window, so out-and-back movement is not standstill.
        window = [v for v in self.scans if v[2] >= older[2]]
        return all(dx <= .012 and dy <= .012 and da <= .02
                   for _, pose, _ in window
                   for dx, dy, da in [_delta(pose, latest[1])])

    def request_due(self, now):
        if (self.error or self.scan_time is None or now-self.scan_time >= SENSOR_TIMEOUT
                or not self.stationary() or self.scan_stamp == self.request_stamp):
            return False
        # Moving filters update themselves. A filter that has stopped responding
        # to motion must fail closed instead of being prodded indefinitely.
        if self.wait_since is not None:
            return False
        last = max(v for v in (self.pose_time, self.request_time, 0.) if v is not None)
        return now-last >= STATIONARY_REFRESH

    def requested(self, now):
        self.request_time, self.request_stamp = now, self.scan_stamp
        self.requests += 1

    def validity(self, now, cloud_age):
        scan_age = None if self.scan_time is None else now-self.scan_time
        tf_age = None if self.tf_time is None else now-self.tf_time
        pose_age = None if self.pose_time is None else now-self.pose_time
        waiting = None if self.wait_since is None else now-self.wait_since
        reason = self.error
        if not reason and (scan_age is None or scan_age >= SENSOR_TIMEOUT):
            reason = '定位雷达数据未更新'
        if not reason and (tf_age is None or tf_age >= SENSOR_TIMEOUT):
            reason = 'AMCL 地图变换未更新'
        if not reason and (pose_age is None or pose_age >= MAX_ESTIMATE_AGE
                           or not _valid([cloud_age]) or not 0 <= cloud_age < MAX_ESTIMATE_AGE):
            reason = 'AMCL 位姿或候选位置超过有效期'
        if not reason and waiting is not None and waiting >= RESPONSE_TIMEOUT:
            reason = '机身已运动，AMCL 未及时更新位姿'
        return dict(policy=POLICY, fresh=reason is None, reason=reason,
                    scan_age_s=scan_age, tf_age_s=tf_age, pose_age_s=pose_age,
                    motion_update_wait_s=waiting, stationary=self.stationary(),
                    stationary_refresh_s=STATIONARY_REFRESH,
                    max_estimate_age_s=MAX_ESTIMATE_AGE,
                    no_motion_requests=self.requests,
                    estimate_held=bool(reason is None and pose_age > RESPONSE_TIMEOUT))
