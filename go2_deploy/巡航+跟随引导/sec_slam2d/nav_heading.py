"""Bounded terminal-heading task around the installed Foxy Nav2 Spin action.

No SDK, ROS imports, network, or motor writes. The runtime exclusively owns the
motion lease. DWB must finish cancellation and the body must settle before Spin.
Spin receives one relative odometry turn; map corrections cannot reverse it.
The runtime always verifies the stopped map pose after action success.
"""
import math
from .localization_guard import TerminalEvidenceMonitor
from .nav_config import GOAL_YAW_TOLERANCE, HEADING_MAX_RPS
from .nav_goal_position import GoalPositionLatch
from .nav_rotation_safety import rotation_clear
from .nav_correction import CorrectionReview, localization_correction, correction_level

REVISION = 'nav2_spin_no_soft_review_20261028'
ZERO = [0., 0., 0.]


def path_heading(prepared, local, goal):
    """Nav2 Rotation Shim policy using path geometry, not waypoint final yaw.

    Align only large (>60 degree) new-path changes, outside the arrival area.
    Existing terminal heading and observation policy retain near-goal control.
    """
    pose=local['map_pose'];xy=prepared['xy']
    if math.hypot(pose[0]-goal['x'],pose[1]-goal['y'])<=.40:return None
    if not xy or any(len(p)!=2 or not all(math.isfinite(v) for v in p) for p in xy):
        raise ValueError('起步路径缺少有效坐标')
    start=min(range(len(xy)),key=lambda i:math.hypot(xy[i][0]-pose[0],xy[i][1]-pose[1]))
    target=xy[-1]
    for point in xy[start:]:
        if math.hypot(point[0]-pose[0],point[1]-pose[1])>=.5:
            target=point;break
    dx,dy=target[0]-pose[0],target[1]-pose[1]
    if math.hypot(dx,dy)<.10:return None
    yaw=math.atan2(dy,dx)
    return yaw if abs((yaw-pose[2]+math.pi)%(2*math.pi)-math.pi)>math.pi/3 else None


def relative_target(goal_yaw, map_yaw):
    error = (goal_yaw-map_yaw+math.pi) % (2*math.pi)-math.pi
    # Stop inside the native goal window, leaving room for physical settling.
    return math.copysign(max(0., abs(error)-GOAL_YAW_TOLERANCE), error)


class TerminalSpin:
    def __init__(self, goal, local, send_goal, controller_result, now, maximum, position_gate=None, path_start=False, localization_timeout=8.):
        self.path_start=path_start
        self.evidence_monitor = TerminalEvidenceMonitor()
        self.goal = dict(goal); self.send_goal = send_goal
        self.controller_result = controller_result
        self.started = now; self.phase_started = now; self.phase = 'settling'
        self.maximum = min(HEADING_MAX_RPS, maximum)
        self.anchor = {k:list(local[k]) if k in ('map_pose','pose') else local.get(k)
                       for k in ('map_pose','pose','source_stamp')}
        self.origin = dict(self.anchor)
        self.position_gate = position_gate if position_gate is not None else GoalPositionLatch(goal, local)
        self.position_status = self.position_gate.status(local)
        self.review = CorrectionReview(timeout=localization_timeout); self.review_count = 0
        self.review_wait_s = 0.
        self.last_correction = None; self.review_status = None; self.cancel_requested = False
        self.last_source = local.get('source_stamp'); self.samples = 0
        self.stable_since = None; self.quality_since = None
        self.ack = None; self.handle = None; self.result = None; self.closed = False
        self.target = None; self.command = None; self.command_time = None
        self.spin_started = None; self.best_travel = 0.; self.progress_time = now
        self.spin_anchor = None; self.travel = 0.; self.previous_yaw = None

    def _active_elapsed(self, now):
        pending = now-self.phase_started if self.phase=='review' and self.review.timeout is None else 0.
        return max(0.,now-self.started-self.review_wait_s-pending)

    def status(self, now):
        return dict(policy=REVISION, purpose='path_start' if self.path_start else 'terminal', phase=self.phase, elapsed_s=round(now-self.started,2),
                    target_relative_deg=None if self.target is None else round(math.degrees(self.target),2),
                    traveled_deg=round(math.degrees(self.travel),2), max_rate_rps=self.maximum,
                    review_count=self.review_count, max_reviews=2 if self.review.timeout is not None else None, correction=self.last_correction,
                    review=self.review_status, wall_limit_s=35 if self.review.timeout is not None else None,
                    active_limit_s=35, active_elapsed_s=self._active_elapsed(now),
                    position_policy=self.position_status)

    def receive_velocity(self, command, now):
        if not self.closed and self.phase in ('ack','turning'):
            self.command = list(command); self.command_time = now

    def cancel(self):
        self.closed = True
        self._cancel_action()
        # The acknowledgement callback also cancels a late accepted goal.

    def _cancel_action(self):
        if self.handle is not None and not self.cancel_requested:
            self.cancel_requested = True
            self.handle.cancel_goal_async()

    def _action_stopped(self):
        # A cancellation acknowledgement alone does not mean the action ended.
        if self.controller_result is not None and not self.controller_result.done():return False
        if self.ack is not None:
            if not self.ack.done():return False
            accepted=self.ack.result()
            if accepted.accepted and (self.handle is None or self.result is None):return False
        return self.result is None or self.result.done()

    def _accepted(self, future):
        try:
            handle = future.result()
            if handle is not None and handle.accepted:
                self.handle = handle
                self.result = handle.get_result_async()
                if self.closed or self.phase == 'review': self._cancel_action()
        except Exception:
            pass  # step reports the failure while the motor gate receives zero.

    def step(self, local, body, grid, now, quality_ok):
        idle = dict(velocity=list(ZERO),message='等待停稳后对齐新路径方向' if self.path_start else '已到位置，等待停稳后调整最终朝向')
        if self.closed:return dict(idle,error='末端转向已取消')
        if self._active_elapsed(now)>35:return dict(idle,error='末端转向超过35秒，已停车')
        pose=local.get('map_pose');odom=local.get('pose')
        if not pose or not odom or not all(math.isfinite(v) for v in list(pose)+list(odom)):
            return dict(idle,error='末端转向缺少有效定位')
        position_error = self.position_gate.error(self.goal, local,
            allow_correction_review=bool(self.path_start and self.review.request_relocalization))
        self.position_status = self.position_gate.status(local)
        if position_error:return dict(idle,error=position_error)
        if math.hypot(odom[0]-self.origin['pose'][0],odom[1]-self.origin['pose'][1])>.25:
            return dict(idle,error='原地转向期间机身平移超过25厘米，已停车')
        self.last_correction=localization_correction(self.anchor,local)
        total_correction=localization_correction(self.origin,local)
        # Ordinary AMCL corrections must not cancel/reseed an odometry Spin.
        # Keep only the existing catastrophic discontinuity and physical-motion guards.
        if total_correction['translation_m']>2. or total_correction['rotation_rad']>.7:
            return dict(idle,error='末端转向定位大幅跳变，已停车；请重新定位')
        if not quality_ok:
            if self.quality_since is None:self.quality_since=now
            self.stable_since=None;self.samples=0
            if now-self.quality_since>8:return dict(idle,error='末端转向等待定位恢复超过8秒，已停车')
            return dict(idle,message='末端转向暂停，等待定位稳定')
        self.quality_since=None
        if self.phase=='verifying':
            sport=body.get('sport') or {};v=sport.get('velocity',[9.,9.])
            settled=self._action_stopped() and math.hypot(*v[:2])<=.05 and abs(sport.get('yaw_speed',9.))<=.08
            if not settled:self.stable_since=None;self.samples=0
            elif local.get('source_stamp')!=self.last_source:
                if self.stable_since is None:self.stable_since=now
                self.samples+=1
            self.last_source=local.get('source_stamp')
            if settled and self.samples>=3 and now-self.stable_since>=.6:
                error=abs((self.goal['yaw']-pose[2]+math.pi)%(2*math.pi)-math.pi)
                if error>math.radians(15):return dict(idle,error='起步转向结束后方向仍未对齐，已停车；请核对障碍和定位')
                return dict(idle,done=True)
            if now-self.phase_started>8:return dict(idle,error='起步转向结束后未能确认停稳，已停车')
            return dict(idle,message='起步转向已结束，正在停稳复核路径朝向')
        if self.phase=='settling':
            sport=body.get('sport') or {};v=sport.get('velocity',[9.,9.])
            stopped=self.controller_result is None or self.controller_result.done()
            settled=stopped and math.hypot(*v[:2])<=.05 and abs(sport.get('yaw_speed',9.))<=.08
            if not settled:self.stable_since=None;self.samples=0
            elif local.get('source_stamp')!=self.last_source:
                if self.stable_since is None:self.stable_since=now
                self.samples+=1
            self.last_source=local.get('source_stamp')
            if settled and self.samples>=3 and now-self.stable_since>=.6:
                self.target=relative_target(self.goal['yaw'],pose[2])
                if abs(self.target)<1e-6:return dict(idle,done=True)
                self.spin_anchor=list(odom);self.previous_yaw=odom[2]
                self.phase='ack';self.phase_started=now;self.progress_time=now
                self.ack=self.send_goal(self.target)
                self.ack.add_done_callback(self._accepted)
            elif now-self.phase_started>8:return dict(idle,error='末端转向前未能确认控制器和机身停稳')
            return idle
        if self.phase=='ack':
            if not self.ack.done():
                if now-self.phase_started>3:return dict(idle,error='Nav2 Spin 启动响应超时')
                return idle
            handle=self.ack.result()
            if not handle.accepted:return dict(idle,error='Nav2 Spin 拒绝末端转向')
            self.handle=handle
            if self.result is None:self.result=handle.get_result_async()
            self.phase='turning';self.spin_started=now;self.progress_time=now
        if self.result.done():
            status=self.result.result().status
            if status==4:
                # Foxy also reports success for collision exits: do NOT declare
                # arrival here. Runtime's stopped pose check is authoritative.
                if self.path_start:
                    self.phase='verifying';self.phase_started=now;self.stable_since=None;self.samples=0
                    self.last_source=local.get('source_stamp')
                    return idle
                return dict(idle,done=True)
            return dict(idle,error='Nav2 Spin 未完成，动作状态码 %s'%status)
        delta=(odom[2]-self.previous_yaw+math.pi)%(2*math.pi)-math.pi
        self.travel+=delta;self.previous_yaw=odom[2]
        directed=math.copysign(1.,self.target)*self.travel
        if directed>self.best_travel+math.radians(2):
            self.best_travel=directed;self.progress_time=now
        if directed < -math.radians(10):return dict(idle,error='实际转向与 Nav2 目标方向不符，已停车')
        if now-self.progress_time>8 or now-self.spin_started>20:
            return dict(idle,error='Nav2 末端转向未取得足够进展，已停车')
        if self.command is None or now-self.command_time>.35:
            if now-self.spin_started>1:return dict(idle,error='Nav2 Spin 速度输出超时')
            return idle
        vx,vy,rate=self.command
        if not all(math.isfinite(v) for v in self.command) or abs(vx)+abs(vy)>.001 or abs(rate)>self.maximum+.001 or rate*self.target<-.0001:
            return dict(idle,error='Nav2 Spin 输出了无效或反向速度，已停车')
        if abs(rate)>.001:
            allowed,reason=rotation_clear(grid,local,rate)
            if not allowed:return dict(idle,error=reason+'，已停止末端转向')
        return dict(velocity=[0.,0.,rate],message='Nav2 正在对齐新路径方向' if self.path_start else 'Nav2 正在沿最短方向调整最终朝向')
