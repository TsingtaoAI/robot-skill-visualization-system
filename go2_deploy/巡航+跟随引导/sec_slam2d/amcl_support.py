"""Foxy AMCL bootstrap and observable convergence; never owns a motion client."""
import math,time
import numpy as np
from .amcl_update_policy import AmclUpdatePolicy

REVISION='beam_skip_20261012'

def parameters():
    return dict(use_sim_time=True,base_frame_id='sec_live_base',odom_frame_id='sec_live_odom',
        global_frame_id='sec_live_map',scan_topic='/sec_live/scan',map_topic='/sec_nav/map',
        robot_model_type='omnidirectional',laser_model_type='likelihood_field_prob',
        do_beamskip=True,beam_skip_distance=.5,beam_skip_threshold=.3,beam_skip_error_threshold=.9,
        min_particles=1000,max_particles=6000,max_beams=120,pf_err=.03,pf_z=.99,
        alpha1=.3,alpha2=.3,alpha3=.3,alpha4=.3,alpha5=.2,
        laser_min_range=.05,laser_max_range=10.,laser_likelihood_max_dist=2.,
        sigma_hit=.15,z_hit=.8,z_rand=.2,z_max=0.,z_short=0.,
        update_min_d=.05,update_min_a=.05,resample_interval=1,
        recovery_alpha_fast=0.,recovery_alpha_slow=0.,tf_broadcast=True,
        transform_tolerance=.2,set_initial_pose=False,always_reset_initial_pose=True)

def new_update_policy():
    config=parameters()
    return AmclUpdatePolicy(config['update_min_d'],config['update_min_a'])

def particle_summary(particles,pose):
    p=np.asarray(particles,dtype=float).reshape(-1,3)
    p=p[np.isfinite(p).all(axis=1)]
    if len(p)<50:return dict(concentrated=False,count=len(p),fraction=0.,xy90_m=None,yaw90_deg=None)
    d=np.linalg.norm(p[:,:2]-pose[:2],axis=1)
    a=np.abs(np.arctan2(np.sin(p[:,2]-pose[2]),np.cos(p[:,2]-pose[2])))
    fraction=float(np.mean((d<=.40)&(a<=math.radians(20))))
    return dict(concentrated=fraction>=.90,count=len(p),fraction=fraction,
        xy90_m=float(np.quantile(d,.90)),yaw90_deg=float(np.degrees(np.quantile(a,.90))))

def confidence(covariance,particles,pose):
    c=np.asarray(covariance,dtype=float)
    if c.size!=36 or not np.isfinite(c).all():return dict(ready=False,message='定位协方差无效')
    xy=c.reshape(6,6)[:2,:2];values=np.linalg.eigvalsh((xy+xy.T)/2)
    if values.min()<-.000001 or c[35]<0:return dict(ready=False,message='定位协方差无效')
    std_xy=math.sqrt(max(0.,float(values.max())));std_yaw=math.sqrt(c[35])
    cloud=particle_summary(particles,pose)
    good=std_xy<=.15 and std_yaw<=math.radians(10) and cloud['concentrated']
    reasons=[]
    if std_xy>.15:reasons.append('位置不确定性 %.1f cm，要求不超过 15 cm'%(std_xy*100))
    if std_yaw>math.radians(10):reasons.append('朝向不确定性 %.1f°，要求不超过 10°'%math.degrees(std_yaw))
    if not cloud['concentrated']:reasons.append('集中候选 %.0f%%，要求至少 90%%'%(cloud['fraction']*100))
    return dict(ready=good,message='定位候选已集中' if good else '；'.join(reasons),
        std_xy_m=std_xy,std_yaw_deg=math.degrees(std_yaw),particles=cloud)

class AmclSession:
    def __init__(self,node,mode,seed):
        from geometry_msgs.msg import PoseWithCovarianceStamped,PoseArray
        from std_srvs.srv import Empty
        from rclpy.qos import QoSProfile,ReliabilityPolicy,DurabilityPolicy
        self.node=node;self.mode=mode;self.seed=seed;self.pose=None;self.cloud=[]
        self.pose_time=0.;self.cloud_time=0.;self.seed_time=0.;self.initialized=False
        self.pending=None;self.pending_kind=None;self.last_update=0.;self.error=None
        self.status_key=None;self.status_cache=None
        self.minimum_stamp=None;self.seed_xy_std=.75;self.seed_yaw_std=math.radians(30)
        self.update_policy=new_update_policy();self.cloud_stamp=None
        self.pose_type=PoseWithCovarianceStamped;self.empty_type=Empty
        self.publisher=node.create_publisher(PoseWithCovarianceStamped,'/sec_nav/initialpose',1)
        q=QoSProfile(depth=1,reliability=ReliabilityPolicy.RELIABLE,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.subs=[node.create_subscription(PoseWithCovarianceStamped,'/sec_nav/amcl_pose',self.pose_cb,q),
            node.create_subscription(PoseArray,'/sec_nav/particlecloud',self.cloud_cb,
                QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT))]
        self.global_client=node.create_client(Empty,'/sec_nav/reinitialize_global_localization')
        self.update_client=node.create_client(Empty,'/sec_nav/request_nomotion_update')
    def reseed(self, seed, xy_std=.75, yaw_std=math.radians(30)):
        if self.pending:self.pending.cancel()
        self.pending=None;self.pending_kind=None
        self.seed=list(seed);self.mode='manual';self.initialized=False;self.pose=None;self.cloud=[]
        self.pose_time=0.;self.cloud_time=0.;self.seed_time=0.;self.last_update=0.
        self.error=None;self.status_key=None;self.status_cache=None
        self.update_policy=new_update_policy();self.cloud_stamp=None
        self.seed_xy_std=xy_std;self.seed_yaw_std=yaw_std
        self.minimum_stamp=self.node.get_clock().now().nanoseconds*1e-9

    def accepts(self, msg):
        minimum=getattr(self,'minimum_stamp',None)
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        return minimum is None or (self.seed_time>0 and stamp>minimum)

    def observe_scan(self,stamp,odom):
        self.update_policy.observe_scan(stamp,odom,time.monotonic())
    def observe_tf(self,stamp):
        self.update_policy.observe_tf(stamp,time.monotonic())
    def pose_cb(self,msg):
        if not self.accepts(msg):return
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        if not self.update_policy.observe_pose(stamp,time.monotonic()):return
        p=msg.pose.pose;q=p.orientation
        self.pose=dict(xy_yaw=[p.position.x,p.position.y,math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))],
            covariance=list(msg.pose.covariance),stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9)
        self.pose_time=time.monotonic()
    def cloud_cb(self,msg):
        if not self.accepts(msg):return
        stamp=msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
        if not math.isfinite(stamp) or (self.cloud_stamp is not None and stamp<=self.cloud_stamp):return
        self.cloud_stamp=stamp
        self.cloud=[[p.position.x,p.position.y,math.atan2(2*(p.orientation.w*p.orientation.z+p.orientation.x*p.orientation.y),1-2*(p.orientation.y**2+p.orientation.z**2))] for p in msg.poses]
        self.cloud_time=time.monotonic()
    def activate(self):
        import rclpy
        from lifecycle_msgs.srv import ChangeState
        from lifecycle_msgs.msg import Transition
        client=self.node.create_client(ChangeState,'/sec_live_amcl/change_state')
        try:
            if not client.wait_for_service(timeout_sec=10):raise RuntimeError('AMCL 生命周期服务未启动')
            for code in [Transition.TRANSITION_CONFIGURE,Transition.TRANSITION_ACTIVATE]:
                req=ChangeState.Request();req.transition.id=code;future=client.call_async(req)
                rclpy.spin_until_future_complete(self.node,future,timeout_sec=10)
                if not future.done() or not future.result().success:raise RuntimeError('AMCL 生命周期启动失败')
        finally:self.node.destroy_client(client)
    def tick(self,have_scan):
        now=time.monotonic()
        if self.pending:
            if not self.pending.done():
                if now-self.last_update>5:self.error='AMCL 重定位服务响应超时'
                return
            try:self.pending.result()
            except Exception as exc:self.error='AMCL 服务失败：'+str(exc)
            else:
                if self.pending_kind=='global':
                    self.initialized=True;self.pose=None;self.cloud=[];self.pose_time=0.;self.cloud_time=0.
                    self.update_policy=new_update_policy();self.cloud_stamp=None
            self.pending=None
        if self.error or not have_scan:return
        if not self.initialized:
            if self.pose and self.pose_time>self.seed_time:
                if self.mode=='auto':
                    if self.global_client.service_is_ready():
                        self.pending=self.global_client.call_async(self.empty_type.Request());self.pending_kind='global';self.last_update=now
                else:self.initialized=True
                return
            if now-self.seed_time>2 and self.publisher.get_subscription_count():
                # A temporary seed allows AMCL to acknowledge receipt of the map
                # before global initialization; it can NEVER pass readiness in auto mode.
                m=self.pose_type();m.header.frame_id='sec_live_map';m.header.stamp=self.node.get_clock().now().to_msg()
                m.pose.pose.position.x=self.seed[0];m.pose.pose.position.y=self.seed[1]
                m.pose.pose.orientation.z=math.sin(self.seed[2]/2);m.pose.pose.orientation.w=math.cos(self.seed[2]/2)
                m.pose.covariance[0]=m.pose.covariance[7]=self.seed_xy_std**2;m.pose.covariance[35]=self.seed_yaw_std**2
                self.seed_time=now;self.publisher.publish(m)
        elif self.update_policy.request_due(now) and self.update_client.service_is_ready():
            self.pending=self.update_client.call_async(self.empty_type.Request());self.pending_kind='update';self.last_update=now
            self.update_policy.requested(now)
    def status(self):
        now=time.monotonic();base=dict(backend='AMCL',mode=self.mode,initialized=self.initialized,ready=False,fresh=False)
        if self.error:return dict(base,message=self.error)
        if not self.initialized or not self.pose:return dict(base,message='正在全图搜索位置' if self.mode=='auto' else '正在修正初始位置')
        base.update(pose_stamp=self.pose['stamp'],pose_age_s=now-self.pose_time,particles_age_s=now-self.cloud_time)
        validity=self.update_policy.validity(now,base['particles_age_s'])
        base['update_status']=validity
        if not validity['fresh']:return dict(base,message=validity['reason'])
        base.update(fresh=True,pose_stamp=self.pose['stamp'],pose_age_s=now-self.pose_time,particles_age_s=now-self.cloud_time)
        key=(self.pose_time,self.cloud_time)
        if key!=self.status_key:
            self.status_cache=confidence(self.pose['covariance'],self.cloud,self.pose['xy_yaw'])
            self.status_cache['candidates']=self.cloud[::max(1,len(self.cloud)//160)][:160]
            self.status_key=key
        base.update(self.status_cache)
        return base
