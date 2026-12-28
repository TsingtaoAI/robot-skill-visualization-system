"""Path-only command shaping for the existing 20 Hz SDK gate.

Design references (not a copy or replacement of the Nav2 controller):
- Nav2 Humble VelocitySmoother: open-loop per-axis acceleration constraints,
  common scaling of velocity deltas.
- Nav2 RPP: reduce translation at high curvature and derive angular speed
  from the same curvature, rather than independently changing turn radius.

No threads, ROS, SDK calls or network I/O. All stop decisions belong to the
existing coordinator/gate. Explicit zero and non-path modes bypass smoothing.
"""
import math
from .nav_config import LATERAL_ACCEL, LATERAL_DECEL

REVISION = "path_velocity_shaping_holonomic_20261102"
# Match existing DWB acceleration assumptions; these are command, not measured
# physical acceleration limits. Emergency and protective reductions bypass them.
LINEAR_ACCEL = .8
LINEAR_DECEL = 1.0
ANGULAR_ACCEL = .8
ANGULAR_DECEL = .8
TURN_RADIUS = .9  # RPP default radius threshold (metres).
TURN_LATERAL_ACCEL = .45  # SEC provisional comfort limit, m/s^2; field validation pending.
MIN_REGULATED_LINEAR = .20  # Do not linger below Go2 walking deadband.
MAX_STEP_SECONDS = .10
NOMINAL_STEP_SECONDS = .05


def turn_target(command):
    """Preserve commanded curvature; never increase either requested speed."""
    vx, vy, wz = map(float, command)
    speed = math.hypot(vx, vy)
    if speed <= 1e-9 or abs(wz) <= 1e-9:
        return [vx, vy, wz], 1.0
    radius = speed / abs(wz)
    scale = min(1.0, radius / TURN_RADIUS,
                math.sqrt(TURN_LATERAL_ACCEL / (speed * abs(wz))))
    # This floor never boosts a planner command below the walking deadband.
    # At the allowed yaw ceiling (1.2), .20 m/s is below the lateral limit.
    scale = min(1.0, max(scale, min(speed, MIN_REGULATED_LINEAR) / speed))
    return [vx * scale, vy * scale, wz * scale], scale


class PathVelocityShaper:
    """Open-loop shaping: previous *sent command*, not noisy speed feedback."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.run_id = None
        self.previous = [0.0, 0.0, 0.0]
        self.last_time = None
        self.report = dict(revision=REVISION, active=False, reason="reset")

    def shape(self, requested, now, run_id, profile=None):
        if (len(requested) != 3 or not all(math.isfinite(v) for v in requested)
                or not math.isfinite(now) or not run_id):
            self.reset()
            raise ValueError("Invalid velocity shaping input")
        requested = list(map(float, requested))
        if profile != "path" or not any(requested):
            # Legacy modes, ring photographs, final Spin and every zero hold
            # retain their exact existing commands. No deceleration tail on stop.
            self.reset()
            self.report.update(reason="non_path" if profile != "path" else "zero_hold")
            return requested
        if self.run_id != run_id:
            self.reset()
            self.run_id = run_id
        elapsed = NOMINAL_STEP_SECONDS if self.last_time is None else now-self.last_time
        if elapsed < 0 or elapsed >= .4:
            # Match the existing gate command deadline, never integrate a long
            # scheduler gap as permission for a large acceleration jump.
            self.previous = [0.0, 0.0, 0.0]
            elapsed = NOMINAL_STEP_SECONDS
        dt = min(MAX_STEP_SECONDS, max(0.0, elapsed))
        target, turn_scale = turn_target(requested)
        before = list(self.previous)
        # A requested zero axis must be zero now: never carry translation into
        # an in-place turn, or stale yaw into a straight trajectory.
        base = [0.0 if abs(t) < 1e-9 else v for v, t in zip(before, target)]
        rates = []
        for index, (current, goal) in enumerate(zip(base, target)):
            accel, decel = ((LATERAL_ACCEL, LATERAL_DECEL) if index == 1 else
                            (LINEAR_ACCEL, LINEAR_DECEL) if index == 0 else
                            (ANGULAR_ACCEL, ANGULAR_DECEL))
            rates.append(accel if abs(goal) >= abs(current) and goal*current >= 0 else decel)
        eta = 1.0
        for current, goal, rate in zip(base, target, rates):
            change = abs(goal-current)
            if change > 1e-12:
                eta = min(eta, rate*dt/change)
        output = [current + eta*(goal-current) for current, goal in zip(base, target)]
        # DWB has already collision-checked its newly reduced command. Never
        # send a higher speed while our comfort ramp catches up. Keep the
        # acceleration ramp; reductions and reversal-to-zero take effect now.
        output = [math.copysign(min(abs(value), abs(goal)), value)
                  if value*goal >= 0 else 0.0 for value, goal in zip(output, target)]
        # Do not emit the previous yaw sign after DWB reverses its requested turn.
        # Reverse through zero, ramping the opposite direction on subsequent ticks.
        if output[2]*target[2] < 0:
            output[2] = 0.0
        self.previous = output
        self.last_time = now
        self.report = dict(revision=REVISION, active=True, profile=profile,
                           target=target, turn_scale=round(turn_scale, 4),
                           delta_scale=round(eta, 4), dt_s=round(dt, 4),
                           output=list(output))
        return list(output)
