"""Motion-bounded mapping scans from deskewed clouds already in odom.

No SDK or ROS publisher is owned here. Unknown angles remain unobserved.
"""
import collections
import math
import numpy as np
from .live_math import world_to_local, wrap


POLICY = 'motion_window_v1'
WINDOWS = {'stationary': .65, 'moving': .35, 'turning': .25}
MIN_BINS = 60
MAX_TRANSLATION = .20
MAX_ROTATION = .20


def observed_bins(body):
    """Match the existing pointcloud_to_laserscan height/range/angle filters."""
    p = np.asarray(body)
    if not len(p):
        return 0
    angle = np.arctan2(p[:, 1], p[:, 0])
    distance = np.hypot(p[:, 0], p[:, 1])
    valid = (np.isfinite(p).all(axis=1) & (p[:, 2] >= .1) &
             (p[:, 2] <= .5) & (distance > 0.) & (distance <= 10.) &
             (angle >= -3.14) & (angle <= 3.14))
    return int(len(np.unique(np.floor((angle[valid] + 3.14) / .0087))))


class MappingAccumulator:
    def __init__(self):
        self.frames = collections.deque(maxlen=32)
        self.poses = collections.deque(maxlen=32)
        self.quiet_since = None
        self.started = None
        self.last_stamp = None
        self.last_valid = None
        self.rejected = 0

    def update(self, stamp, points, pose):
        p = np.asarray(pose, dtype=float)
        if p.shape != (4,) or not np.isfinite(p).all() or not math.isfinite(stamp):
            raise ValueError('Invalid cloud pose or timestamp')
        if self.last_stamp is not None and stamp <= self.last_stamp:
            raise ValueError('Mapping cloud timestamps must increase')
        # Never bridge a sensor interruption with old points.
        if self.last_stamp is not None and stamp - self.last_stamp > .4:
            self.frames.clear(); self.poses.clear()
            self.started = None; self.quiet_since = None
        self.last_stamp = stamp
        if self.started is None:
            self.started = stamp
        self.poses.append((stamp, p.copy()))
        while len(self.poses) > 2 and stamp - self.poses[1][0] >= .25:
            self.poses.popleft()
        dt = stamp - self.poses[0][0]
        old = self.poses[0][1]
        speed = float(np.linalg.norm(p[:2] - old[:2]) / dt) if dt > 0 else 0.
        yaw_speed = abs(wrap(p[3] - old[3])) / dt if dt > 0 else 0.
        quiet = speed <= .04 and yaw_speed <= .06
        if quiet:
            if self.quiet_since is None:
                self.quiet_since = stamp
        else:
            self.quiet_since = None
        mode = 'turning' if yaw_speed > .12 else 'moving'
        if self.quiet_since is not None and stamp - self.quiet_since >= .5:
            mode = 'stationary'
        window = WINDOWS[mode]
        world = np.asarray(points)
        world = world[np.isfinite(world).all(axis=1) &
                      (world[:, 2] >= .2) & (world[:, 2] <= .8)]
        self.frames.append((stamp, world, p.copy()))
        while self.frames and stamp - self.frames[0][0] > window + 1e-6:
            self.frames.popleft()
        # Limit cumulative motion as well as time; a fast turn should not retain
        # points from a substantially different pose, even inside 0.25 seconds.
        selected = []
        travel = rotation = 0.
        following = p
        for frame in reversed(self.frames):
            candidate_travel = travel + float(np.linalg.norm(frame[2][:2] - following[:2]))
            candidate_rotation = rotation + abs(wrap(frame[2][3] - following[3]))
            if selected and (candidate_travel > MAX_TRANSLATION or candidate_rotation > MAX_ROTATION):
                break
            selected.append(frame)
            travel, rotation = candidate_travel, candidate_rotation
            following = frame[2]
        body = world_to_local(np.concatenate([f[1] for f in selected]), p).astype('<f4')
        bins = observed_bins(body)
        span = stamp - selected[-1][0]
        # SLAM may retain only its first scan while standing still. Let that scan
        # collect the stationary window rather than freezing a sparse startup view.
        warming = stamp - self.started < WINDOWS['stationary'] or len(selected) < 2
        ready = not warming and bins >= MIN_BINS
        reason = 'warming_up' if warming else 'insufficient_returns' if not ready else None
        if ready:
            self.last_valid = stamp
        elif not warming:
            self.rejected += 1
        detail = dict(policy=POLICY, mode=mode, ready=ready, reason=reason,
                      target_window_s=window, window_s=float(span), frames=len(selected),
                      points=len(body), observed_bins=bins, minimum_bins=MIN_BINS,
                      speed_mps=speed, yaw_speed_rps=float(yaw_speed),
                      travel_m=travel, rotation_rad=rotation, rejected_scans=self.rejected,
                      last_valid_age_s=None if self.last_valid is None else stamp-self.last_valid)
        return body if ready else None, detail
