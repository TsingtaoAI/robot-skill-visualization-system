"""One goal source for visible tracking and bounded occlusion exploration."""
from collections import deque
import math
import numpy as np
from .target_memory import TargetMotionMemory
from .search_planner import LocalGrid,ViewpointPlanner
from .trial import finite


class PathCoordinator:
    def __init__(self,session,target_id,camera,config,range_config):
        self.session=session;self.target_id=target_id;self.camera=camera;self.config=config;self.range_config=range_config
        self.memory=TargetMotionMemory(camera['fx'],camera['cx']);self.pixels=deque(maxlen=180)
        self.trajectory=deque(maxlen=90);self.depth_stamp=None;self.frame_stamp=None
        self.last_seen=None;self.epoch=None;self.map_epoch=None;self.planner=ViewpointPlanner()
        self.search_travel=0.;self.search_pose=None;self.last_target=None;self.context={}

    def reset(self):
        self.trajectory.clear();self.pixels.clear();self.last_target=None;self.last_seen=None
        self.depth_stamp=self.frame_stamp=None;self.memory.clear();self.memory.poses.clear()
        self.search_travel=0.;self.search_pose=None;self.planner=ViewpointPlanner();self.context={}

    def step(self,state,front,snapshot,now,plan_due=True):
        if plan_due:self.context={}
        target=state.get('target') or {}
        if state.get('session')!=self.session or target.get('id')!=self.target_id:
            raise ValueError('selected_target_changed_or_cleared')
        stamp=state.get('capture_monotonic');received=front.get('received_monotonic');mapped=snapshot.get('received_monotonic')
        if (state.get('state')!='running' or not finite(stamp) or not 0<=now-stamp<=.4
                or front.get('state')!='ready' or not finite(received) or not 0<=now-received<=.5
                or not finite(mapped) or not 0<=now-mapped<=.7):
            return dict(state='waiting_path_sensors',path=[])
        if self.epoch!=state.get('camera_epoch') or self.map_epoch!=snapshot.get('epoch'):
            self.reset();self.epoch=state.get('camera_epoch');self.map_epoch=snapshot.get('epoch')
        self.memory.update_pose(front)
        pose=front.get('robot_pose')
        if not isinstance(pose,list) or len(pose)!=4 or not all(finite(v) for v in pose):
            return dict(state='waiting_path_sensors',path=[])
        robot=[pose[0],pose[1],pose[3]]
        measurement=target.get('measurement') or {}
        visible=target.get('state')=='visible' and measurement.get('observed') and measurement.get('id')==self.target_id
        if visible:
            pixel=measurement.get('u_px')
            if not finite(pixel) or not 0<=pixel<=self.camera['width']:raise ValueError('invalid_image_geometry')
            if self.frame_stamp is None or stamp>self.frame_stamp:
                self.pixels.append((stamp,pixel));self.frame_stamp=stamp;self.last_seen=stamp
            depth=state.get('range_estimate') or {};dt=depth.get('capture_monotonic');raw=depth.get('estimated_depth_m')
            if (depth.get('target_id')==self.target_id and finite(dt) and 0<=now-dt<=.6
                    and finite(raw) and .3<raw<15 and (self.depth_stamp is None or dt>self.depth_stamp)):
                near=min(self.pixels,key=lambda p:abs(p[0]-dt)) if self.pixels else None
                at=self.memory.pose_at(dt)
                # No solver-distance saturation is used for localization.
                z=2.+(raw-self.range_config['range_raw_at_2m'])*self.range_config['range_scale']
                if near and abs(near[0]-dt)<=.12 and at and .3<z<15.:
                    lateral=(self.camera['cx']-near[1])*z/self.camera['fx'];x,y,yaw=at
                    point=np.array([x+math.cos(yaw)*z-math.sin(yaw)*lateral,
                                    y+math.sin(yaw)*z+math.cos(yaw)*lateral])
                    self.trajectory.append((dt,point));self.last_target=point;self.depth_stamp=dt
            self.search_pose=None;self.search_travel=0.
        # Frame/depth timestamp association runs at the observation rate;
        # expensive route selection runs independently at the planning rate.
        if not plan_due:return None
        if self.last_target is None or self.last_seen is None:return dict(state='waiting_target_position',path=[])
        age=now-self.last_seen
        direction=np.zeros(2)
        if len(self.trajectory)>=2:
            recent=[p for t,p in self.trajectory if self.depth_stamp-t<=1.2]
            if len(recent)>1:direction=recent[-1]-recent[0]
        grid=LocalGrid(snapshot)
        if visible:
            if self.depth_stamp is None or now-self.depth_stamp>.8:return dict(state='waiting_target_position',path=[])
            if math.dist(robot[:2],self.last_target)<=self.config['follow_distance_m'] and grid.visible(robot[:2],self.last_target):
                # End yaw is still controlled by Nav2 through a zero-length goal.
                return dict(state='at_follow_distance',path=[robot[:2]],goal=robot[:2],look_at=self.last_target.tolist())
            # Walk backwards along recorded person positions to avoid cutting
            # the inner corner. Never treat the person's route as free space.
            goal=None;remaining=self.config['follow_distance_m'];prior=self.last_target
            for _,p in reversed(list(self.trajectory)[:-1]):
                length=np.linalg.norm(prior-p)
                if length>=remaining:
                    goal=(prior+(p-prior)*remaining/length).tolist();break
                remaining-=length;prior=p
            return self.planner.plan(grid,robot,self.last_target,direction,False,goal)
        if self.search_pose is not None:self.search_travel+=math.dist(robot[:2],self.search_pose)
        self.search_pose=robot[:2]
        if age>self.config['search_seconds'] or self.search_travel>self.config['search_travel_m']:
            return dict(state='search_exhausted',path=[])
        self.context=dict(session=self.session,camera_epoch=self.epoch,target_id=self.target_id,mode='search',updated=now,
            pose=robot,last_target=self.last_target.tolist(),missing_s=age,
            uncertainty_m=.5+.25*math.dist(robot[:2],self.last_target),fx=self.camera['fx'],cx=self.camera['cx'])
        plan=self.planner.plan(grid,robot,self.last_target,direction,True)
        plan.update(missing_s=age,search_travel_m=self.search_travel,last_target=self.last_target.tolist())
        return plan
