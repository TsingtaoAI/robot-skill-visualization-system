"""Persistent odom occupancy from real floor/obstacle points, not polar summaries."""
import math
import numpy as np


class RollingMap:
    def __init__(self,resolution=.1,size=160):
        self.resolution=resolution;self.size=size;self.origin=None;self.epoch=0
        self.free=np.zeros((size,size));self.hit=np.zeros((size,size))
        self.last_pose=None;self.last_stamp=None

    def reset(self,pose):
        self.free.fill(0);self.hit.fill(0);self.epoch+=1
        self.origin=np.floor(np.asarray(pose[:2])/self.resolution).astype(int)-self.size//2

    def recenter(self,pose,stamp):
        if self.origin is None:self.reset(pose)
        if self.last_pose is not None and (stamp<=self.last_stamp or stamp-self.last_stamp>1. or
                np.linalg.norm(np.asarray(pose[:2])-self.last_pose[:2])>.8):self.reset(pose)
        desired=np.floor(np.asarray(pose[:2])/self.resolution).astype(int)-self.size//2
        shift=desired-self.origin
        if np.max(np.abs(shift))>self.size//4:
            dx,dy=map(int,shift)
            if max(abs(dx),abs(dy))>=self.size:self.reset(pose)
            else:
                for array in (self.free,self.hit):
                    array[:]=np.roll(array,(-dy,-dx),axis=(0,1))
                    if dx>0:array[:,-dx:]=0
                    elif dx<0:array[:,:-dx]=0
                    if dy>0:array[-dy:,:]=0
                    elif dy<0:array[:-dy,:]=0
                self.origin=desired
        self.last_pose=np.asarray(pose);self.last_stamp=stamp

    def cells(self,xy):
        return np.floor(np.asarray(xy)/self.resolution).astype(int)-self.origin

    def update(self,pose,stamp,floor_points,obstacle_points):
        self.recenter(pose,stamp)
        floor=np.asarray(floor_points,dtype=float).reshape(-1,2)
        obstacles=np.asarray(obstacle_points,dtype=float).reshape(-1,2)
        robot=np.asarray(pose[:2]);rays=720
        def polar(points):
            d=points-robot;r=np.linalg.norm(d,axis=1)
            bins=(np.floor((np.arctan2(d[:,1],d[:,0])+math.pi)*rays/(2*math.pi)).astype(int)%rays)
            valid=np.isfinite(points).all(axis=1)&(r>.1)&(r<8.)
            return r,bins,valid
        fr,fb,fv=polar(floor);hr,hb,hv=polar(obstacles)
        stops=np.full(rays,np.inf);np.minimum.at(stops,hb[hv],hr[hv])
        # The closest obstacle in neighbouring angular bins also blocks floor
        # clearing. A floor return behind a chair/wall cannot erase its footprint.
        stops=np.minimum.reduce((stops,np.roll(stops,1),np.roll(stops,-1)))
        extent=np.zeros(rays);np.maximum.at(extent,fb[fv],fr[fv])
        extent=np.minimum(extent,stops-self.resolution)
        angles=-math.pi+(np.arange(rays)+.5)*2*math.pi/rays
        # Only actual floor rays clear space; obstacle rays alone do not prove
        # the traversability of the ground (stairs and holes remain unknown).
        distances=np.arange(self.resolution,8.,self.resolution)
        valid=distances[None,:]<=extent[:,None]
        xx=robot[0]+np.cos(angles)[:,None]*distances
        yy=robot[1]+np.sin(angles)[:,None]*distances
        cells=self.cells(np.column_stack((xx[valid],yy[valid])))
        inside=(cells>=0).all(axis=1)&(cells<self.size).all(axis=1)
        cells=cells[inside];self.free[cells[:,1],cells[:,0]]=stamp
        # The current standing footprint is supported even in lidar blind spots.
        # This clears unknown under the robot, never measured obstacles and
        # never space outside its footprint. Collision sweeps use this geometry.
        a,b=np.meshgrid(np.linspace(-.43,.43,int(math.ceil(.86/(self.resolution/4)))+1),
                       np.linspace(-.38,.38,int(math.ceil(.76/(self.resolution/4)))+1))
        c,s=math.cos(pose[3]),math.sin(pose[3])
        body=np.column_stack((c*a.ravel()-s*b.ravel(),s*a.ravel()+c*b.ravel()))+robot
        cells=self.cells(body);inside=(cells>=0).all(axis=1)&(cells<self.size).all(axis=1)
        cells=cells[inside];unhit=self.hit[cells[:,1],cells[:,0]]==0
        cells=cells[unhit];self.free[cells[:,1],cells[:,0]]=stamp
        cells=self.cells(obstacles[hv]);inside=(cells>=0).all(axis=1)&(cells<self.size).all(axis=1)
        cells=cells[inside];self.hit[cells[:,1],cells[:,0]]=stamp

    def snapshot(self,now):
        data=np.full((self.size,self.size),-1,dtype=np.int8)
        data[(self.free>0)&(now-self.free<60)]=0
        data[(self.hit>0)&(self.hit>=self.free)&(now-self.hit<30)]=100
        return dict(frame='odom',epoch=self.epoch,received_monotonic=now,
            resolution=self.resolution,width=self.size,height=self.size,
            origin=(self.origin*self.resolution).tolist(),data=data.ravel().tolist())


def classify_points(points,pose,ground_model):
    """Use the fitted ground and raw 3D points to preserve obstacle heights."""
    p=np.asarray(points,dtype=float);p=p[np.isfinite(p).all(axis=1)]
    if ground_model is None:return np.empty((0,2)),np.empty((0,2))
    normal,offset,_=ground_model;height=p@normal+offset
    delta=p[:,:2]-np.asarray(pose[:2]);c,s=math.cos(pose[3]),math.sin(pose[3])
    bx=c*delta[:,0]+s*delta[:,1];by=-s*delta[:,0]+c*delta[:,1]
    outside=(np.abs(bx)>.40)|(np.abs(by)>.35)
    floor=outside&(np.abs(height)<.035)
    # Map occupancy covers obstacles above the ground including low objects;
    # exclude only returns inside the robot's standing envelope.
    obstacle=outside&(height>.08)&(height<.9)
    return p[floor,:2],p[obstacle,:2]
