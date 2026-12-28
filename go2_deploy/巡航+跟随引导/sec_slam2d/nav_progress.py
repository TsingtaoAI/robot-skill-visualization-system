"""Bounded motion progress, including useful turns but not repeated yaw wobble."""
import math
from .localization_guard import quality_summary
from .nav_config import ARRIVAL_XY_TOLERANCE,ARRIVAL_YAW_TOLERANCE,ARRIVAL_SETTLED_XY_TOLERANCE


def wrap(a):
    return math.atan2(math.sin(a),math.cos(a))


def path_heading(pose,path,goal):
    if not path:return math.atan2(goal['y']-pose[1],goal['x']-pose[0])
    start=min(range(len(path)),key=lambda i:math.hypot(path[i][0]-pose[0],path[i][1]-pose[1]))
    distance=0.;target=path[start]
    for a,b in zip(path[start:-1],path[start+1:]):
        distance+=math.hypot(b[0]-a[0],b[1]-a[1]);target=b
        if distance>=.5:break
    return math.atan2(target[1]-pose[1],target[0]-pose[0])


def goal_window(pose,goal,position_latched=False):
    """The same position AND yaw tolerances as post-stop arrival verification."""
    return bool(pose and len(pose)==3 and all(math.isfinite(v) for v in pose)
                and math.hypot(pose[0]-goal['x'],pose[1]-goal['y'])<=(ARRIVAL_SETTLED_XY_TOLERANCE if position_latched else ARRIVAL_XY_TOLERANCE)
                and abs(wrap(pose[2]-goal['yaw']))<=ARRIVAL_YAW_TOLERANCE)


def terminal_velocity(command,pose,goal,position_latched=False):
    """Reduce final-turn overshoot; retain controller direction and smaller speeds."""
    out=list(command)
    distance=math.hypot(pose[0]-goal['x'],pose[1]-goal['y'])
    angle=abs(wrap(goal['yaw']-pose[2]))
    if distance<=(ARRIVAL_SETTLED_XY_TOLERANCE if position_latched else ARRIVAL_XY_TOLERANCE) and angle<=math.radians(25):
        limit=min(.45,max(.12,1.5*angle))
        out[2]=max(-limit,min(limit,out[2]))
    return out


class MotionProgress:
    def __init__(self,timeout=15.):
        self.timeout=timeout;self.reset()

    def reset(self):
        self.baseline=None;self.phase=None;self.last_time=None;self.last_progress=None
        self.target_heading=None;self.best_angle=None;self.status={}
        self.clear_obstruction()

    def clear_obstruction(self):
        self.blocked_since=None;self.blocked_stamp=None;self.blocked_frames=0
        self.status["obstacle_replan"]=False

    def update(self,odom,pose,goal,path,aligning,now,paused=False,position_latched=False,blocked=False,grid_stamp=None):
        aligning=bool(aligning and math.hypot(pose[0]-goal['x'],pose[1]-goal['y'])<=(ARRIVAL_SETTLED_XY_TOLERANCE if position_latched else ARRIVAL_XY_TOLERANCE))
        phase='heading' if aligning else 'path'
        if self.baseline is None:
            self.baseline=list(odom);self.last_progress=now
        dt=0. if self.last_time is None else max(0.,now-self.last_time)
        self.last_time=now
        if paused:
            self.clear_obstruction()
            self.last_progress+=dt
            return None
        displacement=math.hypot(odom[0]-self.baseline[0],odom[1]-self.baseline[1])
        # Reset angle target only after real odometry translation or a phase
        # change; changing AMCL estimates must not continually reset the timer.
        if self.phase!=phase or (not aligning and displacement>=.08):
            self.clear_obstruction()
            self.baseline=list(odom);self.last_progress=now;self.phase=phase
            self.target_heading=goal['yaw'] if aligning else path_heading(pose,path,goal)
            self.best_angle=abs(wrap(self.target_heading-pose[2]))
        angle=abs(wrap(self.target_heading-pose[2]))
        # A fixed 10-degree reduction is impossible near the goal. Count only
        # improvements over the best accepted error, never back-and-forth yaw.
        required=min(math.radians(10),max(math.radians(1),(self.best_angle-ARRIVAL_YAW_TOLERANCE)*.5)) if aligning else math.radians(10)
        if self.best_angle-angle>=required:
            self.best_angle=angle;self.last_progress=now
        idle=max(0.,now-self.last_progress)
        self.status=dict(phase=phase,without_progress_s=idle,timeout_s=self.timeout,
                         odom_displacement_m=displacement,heading_error_deg=math.degrees(angle),
                         required_improvement_deg=math.degrees(required),goal_window=goal_window(pose,goal,position_latched))
        if (blocked and not aligning and not position_latched
                and type(grid_stamp) in (int,float) and math.isfinite(grid_stamp)):
            if self.blocked_stamp is not None and grid_stamp<self.blocked_stamp:self.clear_obstruction()
            if self.blocked_since is None:self.blocked_since=now
            if self.blocked_stamp is None or grid_stamp>self.blocked_stamp:
                self.blocked_frames+=1;self.blocked_stamp=grid_stamp
        else:self.clear_obstruction()
        self.status['obstacle_replan']=bool(self.blocked_since is not None
            and now-self.blocked_since>=3.0 and self.blocked_frames>=3)
        if self.status['goal_window']:return None
        # Nav2 SimpleProgressChecker owns progress failure. This monitor only
        # reports progress and requests replanning for persistent obstructions.
        self.status['enforced'] = False
        return None


class EndpointReview:
    """Legacy optional pre-goal pause; normal navigation skips this extra stop.

    Localization guards still own actual failures, and ArrivalCheck still
    verifies the stopped final pose. Merely entering 0.5 m is not a fault.
    """
    def __init__(self, enabled=False):
        self.enabled = bool(enabled)
        self.reset()

    def reset(self):
        self.used=False;self.active=False;self.started=None;self.start_stamp=None
        self.last_stamp=None;self.stable_since=None;self.samples=0;self.before=None;self.before_quality=None;self.last_now=None

    def update(self,local,body,goal,now,localization_ok=True,suspended=False):
        if not self.enabled:
            return dict(holding=False, disabled=True, policy='final_arrival_check_only')
        pose=local['map_pose'];stamp=(local.get('localization') or {}).get('pose_stamp')
        dt=0. if self.last_now is None else max(0.,now-self.last_now);self.last_now=now
        if suspended:
            if self.active:self.started+=dt;self.stable_since=None;self.samples=0
            return dict(holding=False,suspended=True)
        if not self.active:
            if not localization_ok:return dict(holding=False)
            if self.used or math.hypot(pose[0]-goal['x'],pose[1]-goal['y'])>.5:
                return dict(holding=False)
            self.used=True;self.active=True;self.started=now;self.start_stamp=stamp
            self.last_stamp=stamp;self.before=list(pose);self.before_quality=quality_summary(local)
            return dict(holding=True,started=True,elapsed_s=0.,samples=0,before_quality=self.before_quality)
        sport=body.get('sport') or {};v=sport.get('velocity',[float('inf')]*3)
        settled=localization_ok and math.hypot(*v[:2])<=.05 and abs(sport.get('yaw_speed',float('inf')))<=.08
        if not settled:self.stable_since=None;self.samples=0
        elif isinstance(stamp,(int,float)) and math.isfinite(stamp) and stamp>self.start_stamp and stamp>self.last_stamp:
            if self.stable_since is None:self.stable_since=now
            self.samples+=1
        if isinstance(stamp,(int,float)) and math.isfinite(stamp):self.last_stamp=stamp
        elapsed=now-self.started
        if settled and self.samples>=2 and self.stable_since is not None and now-self.stable_since>=.6:
            self.active=False
            return dict(holding=False,completed=True,elapsed_s=elapsed,samples=self.samples,
                        before_pose=self.before,after_pose=list(pose),before_quality=self.before_quality,after_quality=quality_summary(local),estimate_shift_m=math.hypot(pose[0]-self.before[0],pose[1]-self.before[1]))
        return dict(holding=True,timed_out=elapsed>=5.,elapsed_s=elapsed,samples=self.samples,before_quality=self.before_quality)
