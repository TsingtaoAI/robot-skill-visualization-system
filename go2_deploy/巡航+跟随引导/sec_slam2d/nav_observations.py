"""Short-window collision observations. Empty angular bins mean unknown, not free."""
import math
from collections import deque
import numpy as np
from .live_math import world_to_local

class ObstacleScan:
    def __init__(self,window=.35,step=.0087):
        self.window=window;self.step=step;self.frames=deque();self.angle_min=-math.pi
        self.bins=int(math.ceil(2*math.pi/step));self.last_stamp=None
    def update(self,stamp,points,pose):
        self.ingest(stamp,points)
        return self.project(pose)

    def ingest(self,stamp,points):
        if self.last_stamp is not None and stamp<=self.last_stamp:raise ValueError('Obstacle scan clock did not advance')
        self.last_stamp=stamp;p=np.asarray(points,dtype=float).reshape(-1,3)
        # Same horizontal band as existing localization; do not silently change
        # the saved map's vertical datum or infer a floor from an unverified plane.
        p=p[np.isfinite(p).all(axis=1)&(p[:,2]>=.20)&(p[:,2]<=.50)]
        self.frames.append((stamp,p))
        while self.frames and stamp-self.frames[0][0]>self.window:self.frames.popleft()

    def project(self,pose):
        if self.last_stamp is None:
            raise ValueError('No obstacle observations received')
        stamp=self.last_stamp
        body=world_to_local(np.concatenate([v[1] for v in self.frames]),pose)
        distance=np.linalg.norm(body[:,:2],axis=1);angle=np.arctan2(body[:,1],body[:,0])
        valid=(distance>=.05)&(distance<=10.)
        idx=np.floor((angle[valid]-self.angle_min)/self.step).astype(int);idx=np.clip(idx,0,self.bins-1)
        ranges=np.full(self.bins,np.inf);np.minimum.at(ranges,idx,distance[valid])
        # Never ray-clear through unobserved directions or manufacture max-range returns.
        ranges[~np.isfinite(ranges)]=-np.inf
        return ranges,dict(source_stamp=stamp,window_s=self.window,frames=len(self.frames),points=int(valid.sum()),observed_bins=int(np.isfinite(ranges).sum()))

def cell_value(grid,xy):
    col,row=np.floor((np.asarray(xy[:2])-grid['origin'])/grid['resolution']).astype(int)
    if not 0<=col<grid['w'] or not 0<=row<grid['h']:return None
    return int(grid['data'][row*grid['w']+col])

def direction(rate):
    return 'left' if rate>.02 else 'right' if rate<-.02 else 'straight'


def local_point(point, transform):
    x,y=point[0]-transform[0],point[1]-transform[1]
    c,s=math.cos(transform[2]),math.sin(transform[2])
    return c*x+s*y,-s*x+c*y


def path_blocked(grid, path, pose, map_to_odom, wall_now):
    """Sample the next 1.8 m against lethal/inscribed local cells.

    Occupied evidence triggers replanning, never authorizes motion. Unknown
    cells and out-of-window paths are left to existing Nav2/quality guards.
    """
    if (not grid or not path or len(path)<2 or not pose
            or not 0<=wall_now-grid.get('wall_time',0)<=1.0):return False
    frame=grid.get('frame')
    if frame not in ('sec_live_map','sec_live_odom'):return False
    if frame=='sec_live_odom' and not map_to_odom:return False
    start=min(range(len(path)),key=lambda i:math.hypot(path[i][0]-pose[0],path[i][1]-pose[1]))
    origin=[*grid['origin'],grid.get('origin_yaw',0.)]
    distance=0.
    for a,b in zip(path[start:-1],path[start+1:]):
        length=math.hypot(b[0]-a[0],b[1]-a[1])
        steps=max(1,int(math.ceil(length/max(.01,grid['resolution']*.5))))
        for j in range(steps+1):
            along=distance+length*j/steps
            if along>1.8:return False
            if along<.4:continue
            point=[a[0]+(b[0]-a[0])*j/steps,a[1]+(b[1]-a[1])*j/steps]
            if frame=='sec_live_odom':point=local_point(point,map_to_odom)
            x,y=local_point(point,origin)
            col,row=math.floor(x/grid['resolution']),math.floor(y/grid['resolution'])
            if 0<=col<grid['w'] and 0<=row<grid['h'] and grid['values'][row,col]>=99:
                return True
        distance+=length
    return False
