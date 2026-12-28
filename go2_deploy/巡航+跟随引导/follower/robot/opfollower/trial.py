"""Bounded, supervised commissioning policy; not the production follow controller.

Forward testing compares estimates to a measured two-metre reference, without
claiming monocular metric calibration. It is limited by both odometry and
commanded travel. No obstacle avoidance is provided: clear-area tests only.
"""
import math


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


class TrialPolicy:
    def __init__(self, session, target_id, forward_reference=None, yaw_solver=None, yaw_deadband=0.):
        if not session or type(target_id) is not int:
            raise ValueError('Explicit observation session and target required')
        if forward_reference is not None and not (
                finite(forward_reference) and 1.5 <= forward_reference <= 3.):
            raise ValueError('Invalid measured-scene reference')
        self.session = session
        self.target_id = target_id
        self.reference = forward_reference
        if yaw_solver is not None and forward_reference is not None:
            raise ValueError('Yaw-only NMPC cannot enable a forward trial')
        self.yaw_solver = yaw_solver
        if not finite(yaw_deadband) or not 0<=yaw_deadband<.8:
            raise ValueError('Invalid yaw actuator deadband')
        self.yaw_deadband = yaw_deadband
        self.previous_yaw = 0.
        self.solver_report = None

    def hold(self):
        if self.yaw_solver is not None and self.previous_yaw != 0.:
            self.yaw_solver.reset()
        self.previous_yaw = 0.
        self.solver_report = None
        return [0., 0., 0.]

    def observation(self, state, now):
        target = state.get('target') or {}
        measurement = target.get('measurement') or {}
        stamp = state.get('capture_monotonic')
        if (state.get('session') == self.session and target.get('id') == self.target_id
                and target.get('state') == 'temporarily_missing'
                and finite(target.get('missing_s')) and 0 <= target['missing_s'] <= 2.
                and finite(stamp) and 0 <= now-stamp <= .4):
            return None
        if (state.get('session') != self.session or state.get('state') != 'running'
                or target.get('id') != self.target_id or target.get('state') != 'visible'
                or measurement.get('id') != self.target_id or not measurement.get('observed')
                or not finite(stamp) or not 0 <= now-stamp <= .4):
            raise ValueError('target_unavailable_or_changed')
        width, u = state.get('width'), measurement.get('u_px')
        if not finite(width) or width <= 0 or not finite(u) or not 0 <= u <= width:
            raise ValueError('invalid_image_geometry')
        offset = (u-width/2)/(width/2)
        return width,u,offset

    def command(self, state, now):
        observation=self.observation(state,now)
        if observation is None:return self.hold()
        width,u,offset=observation
        if self.yaw_solver is not None:
            if width != self.yaw_solver.width:
                raise ValueError('yaw_camera_geometry_changed')
            if abs(offset) <= .10:
                return self.hold()
            self.solver_report = self.yaw_solver.solve(u, self.previous_yaw)
            if not self.solver_report['ok']:
                raise ValueError('yaw_solver_failed')
            yaw = self.solver_report['yaw_rps']
            # The solver predicts physical yaw. This Go2 showed no response at
            # SDK requests .27--.28 rad/s; map through its measured dead zone.
            # Keep the optimizer's applied-input history in physical units.
            sdk_yaw = math.copysign(min(.8,abs(yaw)+self.yaw_deadband),yaw) if yaw else 0.
            self.previous_yaw = math.copysign(max(0.,abs(sdk_yaw)-self.yaw_deadband),sdk_yaw)
            self.solver_report = dict(self.solver_report,sdk_yaw_rps=sdk_yaw,
                                      actuator_deadband_rps=self.yaw_deadband)
            yaw = sdk_yaw
        else:
            # Fixed-speed commissioning baseline, retained for comparison.
            yaw = 0. if abs(offset) <= .10 else -math.copysign(.40, offset)
            self.previous_yaw = yaw
        vx = 0.
        if self.reference is not None:
            depth = state.get('range_estimate') or {}
            captured = depth.get('capture_monotonic')
            value = depth.get('estimated_depth_m')
            if (depth.get('target_id') != self.target_id or not finite(captured)
                    or not 0 <= now-captured <= .6 or not finite(value) or not .3 < value < 4.):
                raise ValueError('no_fresh_trial_range')
            # A scene-specific commissioning threshold, not a metric goal.
            if abs(offset) <= .20 and value > self.reference+.35:
                vx = .20
        return [vx, 0., yaw]


class TravelBudget:
    def __init__(self, yaw_only=False):
        self.yaw_only = yaw_only
        self.origin = None
        self.displacement = 0.
        self.previous = None
        self.distance = self.angle = self.commanded_distance = self.commanded_angle = 0.

    def observe(self, position, yaw):
        if len(position) < 2 or not all(finite(v) for v in position[:2]) or not finite(yaw):
            raise ValueError('invalid_body_pose')
        if self.origin is None:
            self.origin = tuple(position[:2])
        self.displacement = math.hypot(position[0]-self.origin[0], position[1]-self.origin[1])
        if self.previous is not None:
            x, y, old_yaw = self.previous
            self.distance += math.hypot(position[0]-x, position[1]-y)
            self.angle += abs(math.atan2(math.sin(yaw-old_yaw), math.cos(yaw-old_yaw)))
        self.previous = (position[0], position[1], yaw)

    def account(self, command, dt):
        self.commanded_distance += abs(command[0])*dt
        self.commanded_angle += abs(command[2])*dt

    def exhausted(self):
        # Yaw totals are diagnostics only. Keeping the person in view must not
        # end merely because cumulative actual or commanded yaw passes a quota.
        # In-place stepping/odometry jitter must not accumulate into a travel
        # quota. A genuine 30 cm departure from the starting point still stops.
        if self.yaw_only:
            return self.displacement >= .30 or self.commanded_distance > 0.
        return max(self.distance, self.commanded_distance) >= .30
