"""Aligned RGB-D torso-plane RANSAC; tuning choices are not paper-specified."""
import numpy as np


def estimate_depth(depth, box, camera, scale=1., seed=0, trials=64, tolerance_m=.04,
                   crop=(.25,.75,.20,.65)):
    a=np.asarray(depth)
    if a.ndim!=2 or a.shape!=(camera.height,camera.width):raise ValueError('Depth must be aligned to the RGB intrinsics')
    if not np.isfinite(scale) or scale<=0:raise ValueError('Invalid depth scale')
    x1,y1,x2,y2=map(float,box)
    if not np.all(np.isfinite(box)) or x2<=x1 or y2<=y1:raise ValueError('Invalid box')
    left,right,top,bottom=crop
    xa=max(0,int(x1+left*(x2-x1)));xb=min(camera.width,int(x1+right*(x2-x1)))
    ya=max(0,int(y1+top*(y2-y1)));yb=min(camera.height,int(y1+bottom*(y2-y1)))
    if xa>=xb or ya>=yb:return dict(valid=False,reason='empty_crop')
    yy,xx=np.mgrid[ya:yb:3,xa:xb:3];z=a[yy,xx].astype(float)*scale
    valid=np.isfinite(z)&(z>.15)&(z<8.)
    if np.count_nonzero(valid)<24:return dict(valid=False,reason='insufficient_depth')
    z=z[valid];xx=xx[valid];yy=yy[valid]
    pts=np.column_stack(((xx-camera.cx)*z/camera.fx,(yy-camera.cy)*z/camera.fy,z))
    rng=np.random.default_rng(seed);best=None;best_count=0
    for _ in range(trials):
        sample=pts[rng.choice(len(pts),3,replace=False)]
        normal=np.cross(sample[1]-sample[0],sample[2]-sample[0]);norm=np.linalg.norm(normal)
        if norm<1e-9:continue
        normal/=norm
        # A near-vertical viewing ray cannot give a stable torso depth plane.
        if abs(normal[2])<.3:continue
        inliers=np.abs((pts-sample[0])@normal)<tolerance_m
        count=np.count_nonzero(inliers)
        if count>best_count:best,best_count=inliers,count
    if best is None or best_count<max(24,.55*len(pts)):
        return dict(valid=False,reason='mixed_depth')
    inlier_z=z[best];median=float(np.median(inlier_z))
    return dict(valid=True,reason='ransac_torso_plane',optical_depth_m=median,
                inlier_fraction=float(best_count/len(pts)),samples=int(len(pts)),
                spread_m=float(np.percentile(inlier_z,90)-np.percentile(inlier_z,10)))
