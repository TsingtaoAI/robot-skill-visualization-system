import math
import numpy as np
from .geometry import rotation

def wrap(a):return math.atan2(math.sin(a),math.cos(a))

def interpolate_pose(odom,t):
    i=int(np.searchsorted(odom[:,0],t));i=max(1,min(len(odom)-1,i));lo,hi=odom[i-1],odom[i]
    if not lo[0]<=t<=hi[0] or hi[0]-lo[0]>.1:raise ValueError('No nearby bracketing odometry')
    alpha=(t-lo[0])/(hi[0]-lo[0]);pos=lo[1:4]*(1-alpha)+hi[1:4]*alpha
    rl,rh=rotation(lo[4:8]),rotation(hi[4:8]);yl,yh=math.atan2(rl[1,0],rl[0,0]),math.atan2(rh[1,0],rh[0,0]);yaw=wrap(yl+alpha*wrap(yh-yl))
    return [float(pos[0]),float(pos[1]),float(pos[2]),yaw]

def world_to_local(points,pose):
    c,s=math.cos(pose[3]),math.sin(pose[3]);p=np.array(points,copy=True);p[:,:2]=(p[:,:2]-pose[:2])@np.array([[c,-s],[s,c]])
    return p

def relative_pose(pose,origin):
    p=world_to_local(np.array([[pose[0],pose[1],0.]]),origin)[0]
    return [float(p[0]),float(p[1]),wrap(pose[3]-origin[3])]
