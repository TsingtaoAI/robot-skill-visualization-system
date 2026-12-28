"""One continuous follow policy: filtered range, joint NMPC, and front stop.

No automatic identity transfer. Monocular range remains scene-referenced.
The two distance thresholds form a single hysteresis band, not audit votes.
"""
import math
from .trial import TrialPolicy,finite
from .local_avoidance import LocalAvoidance
from .target_memory import TargetMotionMemory


class ContinuousFollowPolicy(TrialPolicy):
    def __init__(self,session,target_id,solver,config,yaw_deadband=.3):
        super().__init__(session,target_id)
        self.forward_solver=solver;self.config=config;self.yaw_deadband=yaw_deadband
        numbers=['goal_distance_m','resume_distance_m','minimum_walk_mps','maximum_walk_mps',
                 'range_filter_tau_s','range_scale','range_raw_at_2m','front_stop_clearance_m']
        if not all(finite(config.get(k)) for k in numbers):raise ValueError('Invalid follow configuration')
        if not (0<config['minimum_walk_mps']<=config['maximum_walk_mps']<=solver.spec['velocity_limit_mps']
                and config['goal_distance_m']==solver.spec['goal_distance_m']<config['resume_distance_m']<5
                and .1<=config['range_filter_tau_s']<=1. and .5<=config['range_scale']<=2.
                and 0<=yaw_deadband<=.3):raise ValueError('Configuration exceeds compiled follow envelope')
        self.previous_control=(0.,0.);self.previous_time=None;self.walking=False;self.centered=False
        self.filtered_range=None;self.range_stamp=None;self.range_epoch=None
        self.reason='ready';self.front={};self.solver_report=None
        self.avoidance=LocalAvoidance(config)
        self.memory=TargetMotionMemory(solver.fx,solver.cx)
        self.prediction_travel=0.;self.prediction_time=None;self.prediction_speed=0.

    def hold(self):
        if any(self.previous_control):self.forward_solver.reset()
        self.previous_control=(0.,0.);self.previous_time=None;self.solver_report=None
        return [0.,0.,0.]

    def update_front(self,front):
        self.front=front or {}
        self.memory.update_pose(self.front)

    def missing_command(self,state,now):
        """One bounded continuation of the selected trajectory, no identity search."""
        # Charge the PREVIOUS applied speed, including the last interval before
        # a stop. Repeated missing frames never refresh the observation deadline.
        if self.prediction_time is not None:
            self.prediction_travel+=self.prediction_speed*max(0.,now-self.prediction_time)
        self.prediction_time=now;self.prediction_speed=0.
        stamp=state.get('capture_monotonic');front=self.front
        received=front.get('received_monotonic')
        if (state.get('state')!='running' or not finite(stamp) or not 0<=now-stamp<=.4
                or not finite(received) or not 0<=now-received<=.5 or front.get('state')!='ready'
                or not front.get('front_observed')):
            self.memory.clear();self.reason='waiting_camera_or_lidar';return self.hold()
        prediction=self.memory.predict(now,state.get('camera_epoch'))
        if prediction is None:
            self.walking=False;self.reason='target_lost' if (state.get('target') or {}).get('state')=='lost' else 'target_temporarily_missing'
            return self.hold()
        geometry=front.get('geometry')
        if not geometry:
            self.reason='prediction_no_observed_path';return self.hold()
        bearing=prediction['bearing_rad']
        # Off-image bearings saturate only the solver input, never the real box.
        pixel=max(0.,min(float(self.forward_solver.width),self.forward_solver.cx-
            self.forward_solver.fx*math.tan(max(-1.3,min(1.3,bearing)))))
        distance=max(.31,min(5.9,prediction['forward_m']))
        budget=min(.4,max(0.,prediction['last_distance_m']-self.config['goal_distance_m']))
        maximum=.25 if prediction['was_walking'] and self.prediction_travel+.025<=budget else 0.
        report=self.forward_solver.solve(distance,pixel,self.previous_control,velocity_limit=maximum)
        if not report['ok']:raise ValueError('follow_solver_failed')
        v=maximum if report['velocity_mps']>=.02 and distance>self.config['goal_distance_m'] else 0.
        w=0. if abs(bearing)<=math.atan2(12.,self.forward_solver.fx) else report['yaw_rps']
        sdk=math.copysign(min(.8,abs(w)+self.yaw_deadband),w) if abs(w)>1e-6 else 0.
        requested=[v,0.,sdk]
        # Reuse the existing avoidance decision, instead of a stricter second
        # rotation gate that deadlocked all predicted turns in the real corner.
        command=self.avoidance.apply(requested,front,distance,pixel,
            fx=self.forward_solver.fx,cx=self.forward_solver.cx,
            deadband=self.yaw_deadband,prediction=True)
        applied=math.copysign(max(0.,abs(command[2])-self.yaw_deadband),command[2])
        self.previous_control=(command[0],applied);self.previous_time=now
        self.prediction_speed=command[0]
        self.reason='target_prediction' if any(command) else (
            'prediction_waiting' if self.avoidance.report['reason']=='clear' else 'prediction_no_observed_path')
        self.solver_report=dict(report,prediction=prediction,prediction_travel_m=self.prediction_travel,
            range_kind='occlusion_prediction_not_measurement',requested_command=requested,
            applied_velocity_mps=command[0],applied_lateral_mps=0.,sdk_yaw_rps=command[2],
            avoidance=self.avoidance.report)
        return command

    def range_observation(self,state,now):
        depth=state.get('range_estimate') or {};stamp=depth.get('capture_monotonic');raw=depth.get('estimated_depth_m')
        if (depth.get('target_id')!=self.target_id or not finite(stamp) or not 0<=now-stamp<=.6
                or not finite(raw) or not .3<raw<15.):
            return None,'waiting_fresh_range'
        measured=2.+(raw-self.config['range_raw_at_2m'])*self.config['range_scale']
        # The two close-range anchors are not a long-range calibration. Saturate
        # the CONTROL state at the solver boundary instead of declaring a fresh
        # far-away target invalid. Keep the original network reading in reports.
        measured=max(.31,min(5.9,measured))
        if self.range_stamp is None or self.range_epoch!=depth.get('epoch') or stamp-self.range_stamp>.6:
            # Start the filter at a non-driving prior. A single far-biased first
            # sample must not cause a walking pulse when the person is near.
            self.filtered_range=min(measured,self.config['goal_distance_m']);self.walking=False
        elif stamp>self.range_stamp:
            alpha=1-math.exp(-(stamp-self.range_stamp)/self.config['range_filter_tau_s'])
            # React immediately to a nearer observation; smooth only receding noise.
            self.filtered_range=min(measured,self.filtered_range+alpha*(measured-self.filtered_range))
        elif stamp<self.range_stamp:raise ValueError('range_clock_regressed')
        self.range_stamp=stamp;self.range_epoch=depth.get('epoch')
        distance=self.filtered_range
        if distance<=self.config['goal_distance_m']:self.walking=False
        elif distance>=self.config['resume_distance_m']:self.walking=True
        return distance,None

    def command(self,state,now):
        target=state.get('target') or {}
        if state.get('session')!=self.session or target.get('id')!=self.target_id:
            raise ValueError('selected_target_changed_or_cleared')
        if target.get('state') in ('lost','temporarily_missing'):
            return self.missing_command(state,now)
        try:observation=self.observation(state,now)
        except ValueError as exc:
            if str(exc)!='target_unavailable_or_changed':raise
            self.memory.clear();self.reason='waiting_camera_observation';return self.hold()
        if observation is None:self.reason='target_temporarily_missing';return self.hold()
        width,pixel,offset=observation
        if width!=self.forward_solver.width:raise ValueError('follow_camera_geometry_changed')
        distance,range_reason=self.range_observation(state,now)
        if distance is None:
            self.walking=False;self.filtered_range=None;self.range_stamp=None;self.range_epoch=None
        front=self.front;received=front.get('received_monotonic')
        if (not finite(received) or not 0<=now-received<=.5 or front.get('state')!='ready'
                or not front.get('front_observed')):
            self.reason='waiting_front_lidar';return self.hold()
        clearance=front.get('front_clearance_m')
        if clearance is not None and not finite(clearance):
            self.reason='front_obstacle';return self.hold()
        # Small noise band; always give NMPC the actual horizontal observation.
        # The previous 32/48px band hid ordinary walking turns from the solver.
        if abs(pixel-width/2)<=12:self.centered=True
        elif abs(pixel-width/2)>=20:self.centered=False
        maximum=self.config['maximum_walk_mps'] if self.walking else 0.
        # With v constrained to zero at EVERY horizon stage, q/z*v is zero:
        # yaw dynamics no longer depend on depth. The reference z here is only
        # a model placeholder, never an estimated distance or permission to walk.
        model_distance=self.config['goal_distance_m'] if distance is None else distance
        report=self.forward_solver.solve(model_distance,pixel,self.previous_control,velocity_limit=maximum)
        if not report['ok']:raise ValueError('follow_solver_failed')
        desired=max(0.,min(maximum,report['velocity_mps']))
        minimum=self.config['minimum_walk_mps']
        v=0. if desired<.02 else max(minimum,desired)
        # Once stepping, bound increases; zero -> proven stepping speed is intentional.
        dt=.05 if self.previous_time is None else max(0.,min(.1,now-self.previous_time))
        v=min(v,self.previous_control[0]+.4*dt) if self.previous_control[0]>0 else min(v,minimum)
        w=0. if self.centered else report['yaw_rps']
        sdk_w=math.copysign(min(.8,abs(w)+self.yaw_deadband),w) if abs(w)>1e-6 else 0.
        requested=[v,0.,sdk_w]
        command=self.avoidance.apply(requested,front,distance,pixel,fx=self.forward_solver.fx,
            cx=self.forward_solver.cx,deadband=self.yaw_deadband)
        v,vy,sdk_w=command
        self.memory.observe(state['capture_monotonic'],state.get('camera_epoch'),pixel,distance,v)
        self.prediction_time=None;self.prediction_speed=0.;self.prediction_travel=0.
        applied_w=math.copysign(max(0.,abs(sdk_w)-self.yaw_deadband),sdk_w)
        self.previous_control=(v,applied_w);self.previous_time=now
        self.reason=('centering_without_range' if sdk_w else 'waiting_fresh_range') if distance is None else (
            'following' if v else 'centering' if sdk_w else 'at_follow_distance')
        if self.avoidance.report['reason']!='clear':self.reason=self.avoidance.report['reason']
        raw=(state.get('range_estimate') or {}).get('estimated_depth_m')
        self.solver_report=dict(report,range_filtered_m=distance,
            range_raw_m=raw if finite(raw) else None,
            range_unavailable_reason=range_reason,
            range_control_saturated=finite(raw) and not .31<2.+(raw-self.config['range_raw_at_2m'])*self.config['range_scale']<5.9,
            range_kind='scene_reference_not_metric_calibration',walking=self.walking,
            applied_velocity_mps=v,applied_lateral_mps=vy,sdk_yaw_rps=sdk_w,front_clearance_m=clearance,
            requested_command=requested,avoidance=self.avoidance.report)
        return command
