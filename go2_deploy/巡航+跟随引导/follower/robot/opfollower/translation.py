"""Scene-referenced, bounded forward trials; no general metric calibration."""
import math
import time
from .trial import TrialPolicy,finite


class SceneRangeReference:
    def __init__(self,near,far,now=None):
        now=time.time() if now is None else now
        for report,actual in ((near,2.),(far,2.5)):
            if (report.get('actual_distance_m')!=actual or report.get('selection_changed',True)
                    or report.get('unique_measurements',0)<16
                    or not finite(report.get('stdev_m')) or not 0<=report['stdev_m']<=.2
                    or not finite(report.get('median_m')) or not .3<report['median_m']<6.
                    or not finite(report.get('created_wall_time'))
                    or not 0<=now-report['created_wall_time']<=1800
                    or len(report.get('target_ids',[]))!=1 or len(report.get('epochs',[]))!=1):
                raise ValueError('Need fresh stable 2 m and 2.5 m observations of the selected target')
        if (not near.get('session') or near['session']!=far.get('session')
                or near['target_ids']!=far['target_ids'] or near['epochs']!=far['epochs']):
            raise ValueError('Range anchors must use the same observation session, target and epoch')
        difference=far['median_m']-near['median_m']
        if not .25<=difference<=1.:
            raise ValueError('Range does not respond plausibly to the measured 0.5 m change')
        self.session=near['session'];self.target_id=near['target_ids'][0];self.epoch=near['epochs'][0]
        self.calibration_target_id=self.target_id
        self.origin=near['median_m'];self.scale=.5/difference

    def bind_reselected_person(self,session,target_id,confirmed_same_person=False):
        # Operator selection may assign a new tracking ID after a long absence.
        # Never infer this link from appearance or transfer it automatically.
        if confirmed_same_person is not True or session!=self.session or type(target_id) is not int:
            raise ValueError('Explicit same-person reselection in this session is required')
        self.target_id=target_id

    def project(self,raw):
        return 2.+(raw-self.origin)*self.scale


class ForwardTrialPolicy(TrialPolicy):
    def __init__(self,session,target_id,reference,solver,yaw_deadband=.3):
        super().__init__(session,target_id)
        if reference.session!=session or reference.target_id!=target_id:
            raise ValueError('Reference is for a different selected target/session')
        if not finite(yaw_deadband) or not 0<=yaw_deadband<=.3:
            raise ValueError('Invalid forward-trial actuator compensation')
        self.range_reference=reference;self.forward_solver=solver;self.yaw_deadband=yaw_deadband
        self.previous_control=(0.,0.);self.last_command_time=None
        self.reason='ready';self.range_trial_m=None

    def hold(self):
        if any(self.previous_control):self.forward_solver.reset()
        self.previous_control=(0.,0.);self.last_command_time=None;self.solver_report=None
        return [0.,0.,0.]

    def command(self,state,now):
        observation=self.observation(state,now)
        if observation is None:
            self.reason='target_temporarily_missing';return self.hold()
        width,u,offset=observation
        if width!=self.forward_solver.width:raise ValueError('follow_camera_geometry_changed')
        depth=state.get('range_estimate') or {};stamp=depth.get('capture_monotonic');raw=depth.get('estimated_depth_m')
        if (depth.get('target_id')!=self.target_id or depth.get('epoch')!=self.range_reference.epoch
                or not finite(stamp) or not 0<=now-stamp<=.6 or not finite(raw) or not .3<raw<6.):
            self.reason='waiting_fresh_range';return self.hold()
        distance=self.range_reference.project(raw);self.range_trial_m=distance
        if not .3<distance<6.:
            self.reason='range_outside_trial_model';return self.hold()
        # One continuous alignment gain; no extra identity or re-acquisition gate.
        alignment=max(0.,1.-abs(u-width/2)/(.25*width))**2
        limit=.15*alignment
        if distance<=self.forward_solver.spec['goal_distance_m']:limit=0.
        pixel=width/2 if abs(offset)<=.10 else u
        report=self.forward_solver.solve(distance,pixel,self.previous_control,velocity_limit=limit)
        if not report['ok']:raise ValueError('follow_solver_failed')
        dt=.05 if self.last_command_time is None else max(0.,min(.1,now-self.last_command_time))
        v=min(limit,max(0.,report['velocity_mps']),self.previous_control[0]+.2*dt)
        if v<.005:v=0.
        w=0. if abs(offset)<=.10 else report['yaw_rps']
        sdk_yaw=math.copysign(min(.8,abs(w)+self.yaw_deadband),w) if abs(w)>1e-6 else 0.
        physical_yaw=math.copysign(max(0.,abs(sdk_yaw)-self.yaw_deadband),sdk_yaw)
        self.previous_control=(v,physical_yaw);self.last_command_time=now
        self.reason='tracking';self.solver_report=dict(report,range_trial_m=distance,
            range_kind='scene_reference_not_metric_calibration',sdk_yaw_rps=sdk_yaw,applied_velocity_mps=v)
        return [v,0.,sdk_yaw]
