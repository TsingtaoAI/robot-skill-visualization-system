"""Observed floor free space plus the existing obstacle height band.

Uses observed floor returns as free-space evidence, rather than treating absent
wall-height returns as free. Floor and obstacle evidence remain separate, so a
farther floor return cannot erase a nearer obstacle. No map/AMCL dependency.
"""
import math
import numpy as np


def ground_plane(points,pose):
    p=np.asarray(points,dtype=float);pose=np.asarray(pose,dtype=float)
    radial=np.linalg.norm(p[:,:2]-pose[:2],axis=1)
    candidates=p[np.isfinite(p).all(axis=1)&(radial>.5)&(radial<3.)&
        (p[:,2]>pose[2]-.7)&(p[:,2]<pose[2]-.15)]
    if len(candidates)<100:return None
    candidates=candidates[::max(1,len(candidates)//1000)]
    rng=np.random.default_rng(13);best=None;best_count=0
    for _ in range(48):
        sample=candidates[rng.choice(len(candidates),3,replace=False)]
        normal=np.cross(sample[1]-sample[0],sample[2]-sample[0]);length=np.linalg.norm(normal)
        if length<1e-6:continue
        normal/=length
        if normal[2]<0:normal=-normal
        if normal[2]<math.cos(math.radians(12)):continue
        offset=-float(np.dot(normal,sample[0]));inside=np.abs(candidates@normal+offset)<.025
        count=int(inside.sum())
        if count>best_count:best_count=count;best=inside
    if best is None or best_count<max(80,.4*len(candidates)):return None
    floor=candidates[best];center=floor.mean(axis=0)
    _,_,vectors=np.linalg.svd(floor-center,full_matrices=False);normal=vectors[-1]
    if normal[2]<0:normal=-normal
    offset=-float(np.dot(normal,center));height=float(np.dot(normal,pose[:3])+offset)
    if normal[2]<math.cos(math.radians(12)) or not .15<height<.65:return None
    return normal,offset,dict(inliers=best_count,samples=len(candidates),body_height_m=height)


def ground_summary(points,pose,config,obstacle_points=None):
    p=np.asarray(points,dtype=float);p=p[np.isfinite(p).all(axis=1)]
    model=ground_plane(p,pose)
    if model is None:return None
    normal,offset,quality=model;height=p@normal+offset
    xy=p[:,:2]-np.asarray(pose[:2]);c=math.cos(pose[3]);s=math.sin(pose[3])
    xy=xy@np.array([[c,-s],[s,c]])
    radius=np.linalg.norm(xy,axis=1);angle=np.arctan2(xy[:,1],xy[:,0])
    self_body=(np.abs(xy[:,0])<config['body_front_m'])&(np.abs(xy[:,1])<config['front_half_width_m'])
    valid=(radius>.05)&(radius<8.)&~self_body
    ground=valid&(np.abs(height)<=.035)
    # Keep the established obstacle height band. Ground fitting supplies free
    # space evidence only; it must not silently turn the dog's own low legs
    # into obstacles or claim that low-object detection has been calibrated.
    low,high=config['source_height_band_m']
    q=p if obstacle_points is None else np.asarray(obstacle_points,dtype=float)
    q=q[np.isfinite(q).all(axis=1)]
    qxy=(q[:,:2]-np.asarray(pose[:2]))@np.array([[c,-s],[s,c]])
    qr=np.linalg.norm(qxy,axis=1);qa=np.arctan2(qxy[:,1],qxy[:,0])
    qself=(np.abs(qxy[:,0])<config['body_front_m'])&(np.abs(qxy[:,1])<config['front_half_width_m'])
    obstacle=(qr>.05)&(qr<8.)&~qself&(q[:,2]>=low)&(q[:,2]<=high)
    sector=np.floor((angle+math.pi)/(2*math.pi/72)).astype(int)%72
    hits=np.full(72,np.inf);free=np.full(72,np.nan)
    qsector=np.floor((qa+math.pi)/(2*math.pi/72)).astype(int)%72
    np.minimum.at(hits,qsector[obstacle],qr[obstacle])
    floor_radius=np.zeros(72);np.maximum.at(floor_radius,sector[ground],radius[ground])
    free[floor_radius>0]=floor_radius[floor_radius>0]
    # Obstacle returns themselves also observe the ray up to the obstacle.
    free[np.isfinite(hits)]=hits[np.isfinite(hits)]
    observed=np.isfinite(free)
    forward=observed&(np.abs(-math.pi+(np.arange(72)+.5)*2*math.pi/72)<=math.radians(15))
    pts=qxy[obstacle];corridor=(pts[:,0]>=config['body_front_m'])&(np.abs(pts[:,1])<=config['front_half_width_m'])
    clearance=float(np.min(pts[corridor,0])-config['body_front_m']) if corridor.any() else None
    def pack(values):return [round(float(v),4) if math.isfinite(v) else None for v in values]
    return dict(front_observed=int(forward.sum())>=3,observed_front_bins=int(forward.sum()),
        front_clearance_m=clearance,observed_bins=int(observed.sum()),ground=quality,
        geometry=dict(angle_min=-math.pi,angle_step=2*math.pi/72,ranges=pack(free),
            obstacle_ranges=pack(hits),free_space_source='observed_floor_and_obstacle_rays'))
