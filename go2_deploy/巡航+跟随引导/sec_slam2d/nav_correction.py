"""Stop, verify fresh localization, then replan with a bounded Nav2 recovery.

Architecture references: Nav2 Foxy navigate_w_replanning_and_recovery.xml and
rbgyhjn/go2-nav2-amcl nav2_params.yaml. Thresholds below are SEC policy, not
upstream defaults. No motor or ROS dependencies.
"""
import math,time
from .nav_translation_constraint import correction_constraint, ENFORCE_DIRECTIONAL_GATE

def wrap(a):return math.atan2(math.sin(a),math.cos(a))

SOFT_TRANSLATION=.25
SOFT_ROTATION=math.radians(10)
HARD_TRANSLATION=.60
HARD_ROTATION=.35

def correction_level(delta):
    x,y=delta['translation_m'],delta['rotation_rad']
    if not all(math.isfinite(v) and v>=0 for v in (x,y)):return 'hard'
    if x>HARD_TRANSLATION or y>HARD_ROTATION:return 'hard'
    if x>SOFT_TRANSLATION or y>SOFT_ROTATION:return 'review'
    return 'normal'

def localization_correction(before,after):
    """Map pose innovation after accounting for measured odometry motion."""
    m0,o0=before['map_pose'],before['pose'];m1,o1=after['map_pose'],after['pose']
    if not all(math.isfinite(v) for p in (m0,o0,m1,o1) for v in p):raise ValueError('定位位姿包含无效数值')
    yaw=wrap(m0[2]-o0[2]);c,s=math.cos(yaw),math.sin(yaw);dx,dy=o1[0]-o0[0],o1[1]-o0[1]
    predicted=[m0[0]+c*dx-s*dy,m0[1]+s*dx+c*dy,wrap(m0[2]+wrap(o1[2]-o0[2]))]
    return dict(translation_m=math.hypot(m1[0]-predicted[0],m1[1]-predicted[1]),
                rotation_rad=abs(wrap(m1[2]-predicted[2])),predicted_map_pose=predicted,
                previous_map_pose=m0,map_pose=m1,previous_odom_pose=o0,odom_pose=o1,
                previous_source_stamp=before.get('source_stamp'),source_stamp=after.get('source_stamp'))

class CorrectionReview:
    """Stopped evidence review; timeout=None retains the task until verified.

    Legacy bounded callers keep their deadline. Neither policy relaxes pose,
    freshness, cancellation or body settling checks. Directional evidence is
    diagnostic-only unless the shared ENFORCE_DIRECTIONAL_GATE policy is enabled.
    """
    def __init__(self, timeout=8.):
        self.timeout = timeout
        self.request_relocalization = None
        self.reset()

    def reset(self):
        self.relocalization_id=None;self.relocalization_attempted=False
        self.active=False;self.started=None;self.origin=None;self.trigger=None
        self.anchor=None;self.good_since=None;self.samples=0;self.last_stamp=None;self.last_constraint=None
        self.motion_anchor=None;self.previous=None;self.require_translation_constraint=False

    def observe(self, local):
        """Reuse the review thresholds for cumulative low-translation drift.

        A fresh anchor requires measured translation, not elapsed time or a
        confident AMCL sample. Evaluate before rebasing so small corrections
        during a turn cannot continually erase their own evidence.
        """
        snapshot={k:list(local[k]) for k in ('map_pose','pose')}
        snapshot['source_stamp']=local.get('source_stamp')
        before=self.previous or snapshot
        self.previous=snapshot
        if self.motion_anchor is None:self.motion_anchor=snapshot
        step=localization_correction(before,local)
        total=localization_correction(self.motion_anchor,local)
        cumulative=(total['translation_m']>step['translation_m'] or
                    total['rotation_rad']>step['rotation_rad']) and correction_level(total)!='normal'
        if correction_level(step)=='hard':cumulative=False
        origin=self.motion_anchor if cumulative else before
        delta=total if cumulative else step
        delta=dict(delta,cumulative=cumulative)
        if not self.active and correction_level(delta)=='normal':
            a=self.motion_anchor['pose'];b=local['pose']
            if math.hypot(b[0]-a[0],b[1]-a[1])>.25:self.motion_anchor=snapshot
        return origin,delta

    def begin(self,before,after,now,require_translation_constraint=False):
        self.reset();self.active=True;self.started=now
        self.require_translation_constraint=bool(require_translation_constraint and ENFORCE_DIRECTIONAL_GATE)
        self.origin={k:before[k] for k in ('map_pose','pose')}
        self.trigger={k:after[k] for k in ('map_pose','pose')}
        self.last_stamp=(after.get('localization') or {}).get('pose_stamp')

    def update(self,local,body,now,localization_ok,controller_stopped):
        if not self.active:return {}
        elapsed=max(0.,now-self.started)
        delta=localization_correction(self.origin,local)
        out=dict(active=True,elapsed_s=elapsed,timeout_s=self.timeout,samples=self.samples,
                 total_translation_m=delta['translation_m'],total_rotation_deg=math.degrees(delta['rotation_rad']))
        hard=correction_level(delta)=='hard'
        if hard and (self.request_relocalization is None or delta['translation_m']>2. or delta['rotation_rad']>.7):
            out['error']='复核期间累计定位修正过大（%.2f 米 / %.1f°），任务已取消'%(delta['translation_m'],math.degrees(delta['rotation_rad']));return out
        if self.timeout is not None and elapsed>=self.timeout:
            out['error']='定位修正复核超过 8 秒，未确认停稳后的连续定位，任务已取消';return out
        stamp=(local.get('localization') or {}).get('pose_stamp')
        fresh_stamp=isinstance(stamp,(int,float)) and math.isfinite(stamp)
        new=fresh_stamp and (self.last_stamp is None or stamp>self.last_stamp)
        if new:self.last_stamp=stamp
        sport=body.get('sport') or {};velocity=sport.get('velocity',[float('inf')]*3)
        settled=(time.time()-body.get('wall_time',0)<1. and math.hypot(*velocity[:2])<=.05 and abs(sport.get('yaw_speed',float('inf')))<=.08)
        if not controller_stopped:reason='等待旧路径控制器退出'
        elif not settled:reason='等待机身停稳'
        elif not localization_ok:reason='等待雷达结构与 AMCL 定位复核通过'
        else:reason='等待至少 3 帧新定位连续稳定 1 秒'
        # Existing terminal/inspection callers retain their policy. Transit
        # drift reviews additionally require evidence along the correction.
        if delta['translation_m']>SOFT_TRANSLATION:
            try:
                self.last_constraint=dict(correction_constraint(local,delta),enforced=self.require_translation_constraint)
            except (KeyError,TypeError,ValueError,IndexError):
                self.last_constraint=dict(ready=False,enforced=self.require_translation_constraint,reason='方向诊断数据无效，仅记录诊断')
            out['translation_constraint']=self.last_constraint
        else:self.last_constraint=None
        good=bool(controller_stopped and settled and localization_ok)
        if self.require_translation_constraint and self.last_constraint and not self.last_constraint['ready']:
            good=False;reason=self.last_constraint['reason']
        # A large innovation never authorizes continuation. With the production
        # reseed adapter it holds the task while AMCL searches near the old pose.
        if hard:good=False;reason='定位修正过大，保持停车并重新定位'
        if (not good and self.request_relocalization is not None and not self.relocalization_attempted
                and elapsed>=3. and controller_stopped and settled
                and (local.get('localization') or {}).get('fresh')):
            self.relocalization_attempted=True
            self.relocalization_id=self.request_relocalization(delta['predicted_map_pose'])
            self.anchor=None;self.good_since=None;self.samples=0
        if self.relocalization_id:
            from .nav_relocalization import verified
            verified_pose,detail=verified(local,self.relocalization_id)
            out['relocalization']=dict(id=self.relocalization_id,verified=verified_pose,message=detail)
            if not verified_pose:good=False;reason=detail
        if not good:self.anchor=None;self.good_since=None;self.samples=0
        elif new:
            shift=localization_correction(self.anchor,local) if self.anchor else None
            if shift is None or shift['translation_m']>.08 or shift['rotation_rad']>math.radians(3):
                self.anchor={k:local[k] for k in ('map_pose','pose')};self.good_since=now;self.samples=1
            else:self.samples+=1
            if self.samples>=3 and now-self.good_since>=1.:
                self.active=False;out.update(active=False,completed=True,reason='定位修正已稳定，重新规划到原航点')
                self.motion_anchor={k:list(local[k]) for k in ('map_pose','pose')}
                self.previous=dict(self.motion_anchor)
        out.update(samples=self.samples,reason=out.get('reason',reason))
        return out
