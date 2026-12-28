"""Stopped arrival verification; existing thresholds and sample rules preserved."""
import math, time
from .live_math import wrap
from .localization_guard import TerminalEvidenceMonitor
from .nav_config import ARRIVAL_XY_TOLERANCE, ARRIVAL_SETTLED_XY_TOLERANCE, ARRIVAL_SETTLED_YAW_TOLERANCE

class ArrivalCheck:
    """Bounded post-stop verification; hysteresis applies only after entering tolerance."""

    def __init__(self, goal, local, position_latched=False, position_gate=None):
        self.evidence_monitor = TerminalEvidenceMonitor()
        self.goal = goal
        self.position_gate = position_gate
        self.started = time.monotonic()
        self.wall = time.time()
        self.source = local.get('source_stamp', 0)
        self.last_source = self.source
        self.stable_since = None
        self.samples = 0
        self.measurement = None
        self.accept_since = None
        self.accept_samples = 0
        self.anchor = {k: local.get(k) for k in ('map_pose', 'pose', 'source_stamp')}
        self.xy_limit = ARRIVAL_SETTLED_XY_TOLERANCE if position_latched else ARRIVAL_XY_TOLERANCE
        self.yaw_limit = ARRIVAL_SETTLED_YAW_TOLERANCE

    def update(self, local, body, error=None, now=None):
        now = time.monotonic() if now is None else now
        pose = local.get('map_pose')
        source = local.get('source_stamp', 0)
        sport = body.get('sport') or {}
        fresh = not error and local.get('wall_time', 0) > self.wall and (source > self.source) and (time.time() - body.get('wall_time', 0) < 1)
        valid = fresh and pose and (len(pose) == 3) and all((math.isfinite(v) for v in pose))
        velocity = sport.get('velocity', [float('inf')] * 3)
        yaw_speed = sport.get('yaw_speed', float('inf'))
        settled = valid and math.hypot(*velocity[:2]) <= 0.05 and (abs(yaw_speed) <= 0.08)
        new = source != self.last_source
        if valid:
            self.measurement = dict(distance_m=math.hypot(pose[0] - self.goal['x'], pose[1] - self.goal['y']), yaw_rad=abs(wrap(pose[2] - self.goal['yaw'])), source_stamp=source, pose=pose)
        measured = self.measurement
        position_error = self.position_gate.error(self.goal, local) if self.position_gate and valid else None
        if position_error:
            return dict(arrived=False, retry_heading=False, message=position_error, error=measured)
        # A native Spin handoff retains the already accepted XY condition.
        # Freshness, stationary-body checks and final yaw tolerance still apply.
        xy_ok = bool(valid and (self.position_gate is not None or measured['distance_m'] <= self.xy_limit))
        if measured and self.position_gate:
            measured['position_acceptance'] = self.position_gate.status(local)
        within = settled and xy_ok and (measured['yaw_rad'] <= self.yaw_limit)
        if not settled:
            self.stable_since = None
            self.samples = 0
        elif new:
            self.samples += 1
            if self.stable_since is None:
                self.stable_since = now
        if not within:
            self.accept_since = None
            self.accept_samples = 0
        elif new:
            self.accept_samples += 1
            if self.accept_since is None:
                self.accept_since = now
        if valid:
            self.last_source = source
        if within and self.accept_samples >= 2 and (now - self.accept_since >= 0.6):
            return dict(arrived=True, message='已到达 ' + self.goal['name'], error=measured)
        if now - self.started < 4:
            return None
        stable = settled and self.samples >= 2 and (now - self.stable_since >= 0.6)
        retry = bool(stable and xy_ok and (self.yaw_limit < measured['yaw_rad'] <= math.radians(25)))
        if not stable:
            message = '已停车，未取得稳定的新定位，无法确认到点' + ('：' + error if error else '')
        else:
            message = '已停车；距目标 %.2f 米，朝向还差 %.1f°（要求 ≤%.2f 米 / %.0f°）' % (measured['distance_m'], math.degrees(measured['yaw_rad']), self.xy_limit, math.degrees(self.yaw_limit))
        return dict(arrived=False, retry_heading=retry, message=message, error=measured)
