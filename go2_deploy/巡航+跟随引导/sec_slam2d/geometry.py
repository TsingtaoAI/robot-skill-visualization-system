import math
import numpy as np

THETA=math.radians(15.1)
LEGACY_R=np.array([[-math.cos(THETA),0,math.sin(THETA)],[0,1,0],[-math.sin(THETA),0,-math.cos(THETA)]])
LEGACY_T=np.array([0.,0.,-.046825])

def rotation(q):
    q=np.asarray(q,dtype=float)
    if q.shape!=(4,) or not np.isfinite(q).all() or np.linalg.norm(q)<.5:raise ValueError('Invalid quaternion')
    x,y,z,w=q/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def xyz(message):
    fs={f.name:f for f in message.fields};names=['x','y','z']
    if any(k not in fs or fs[k].datatype!=7 or fs[k].count!=1 for k in names):raise ValueError('Expected named float32 XYZ fields')
    dt=np.dtype(dict(names=names,formats=[('>' if message.is_bigendian else '<')+'f4']*3,offsets=[fs[k].offset for k in names],itemsize=message.point_step))
    raw=bytes(message.data);rows=[]
    if len(raw)<message.row_step*message.height:raise ValueError('Truncated cloud')
    for i in range(message.height):
        a=np.frombuffer(raw[i*message.row_step:i*message.row_step+message.width*message.point_step],dtype=dt)
        rows.append(np.stack([a[k] for k in names],axis=1))
    p=np.concatenate(rows);return p[np.isfinite(p).all(1)&np.any(p!=0,axis=1)]

def fit_floor(points,seed=17):
    """Diagnostic plane only: cannot identify absolute yaw or prove extrinsics."""
    p=np.asarray(points);rng=np.random.RandomState(seed)
    mask=(np.linalg.norm(p[:,:2],axis=1)>.6)&(np.linalg.norm(p[:,:2],axis=1)<4)&(p[:,2]<-.1)&(p[:,2]>-1.5)
    p=p[mask]
    if len(p)<200:raise ValueError('Not enough possible floor observations')
    p=p[rng.choice(len(p),min(len(p),5000),replace=False)]
    best=None;best_n=0
    for _ in range(180):
        a=p[rng.choice(len(p),3,replace=False)];n=np.cross(a[1]-a[0],a[2]-a[0]);mag=np.linalg.norm(n)
        if mag<1e-6:continue
        n/=mag
        if n[2]<0:n=-n
        if n[2]<.75:continue
        d=float(n@a[0]);inside=np.abs(p@n-d)<.025
        if -.9<d<-.15 and int(inside.sum())>best_n:best=(n,d,inside);best_n=int(inside.sum())
    if best is None or best_n<200:raise ValueError('No plausible floor plane; do not invent a calibration')
    n,d,inside=best
    for _ in range(3):
        center=p[inside].mean(0);_,_,vt=np.linalg.svd(p[inside]-center,full_matrices=False);n=vt[-1]
        if n[2]<0:n=-n
        d=float(n@center);inside=np.abs(p@n-d)<.025
    v=np.cross(n,[0,0,1.]);c=float(n[2]);k=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]])
    r=np.eye(3)+k+k@k/(1+c)
    return dict(normal=n.tolist(),offset=d,rotation=r.tolist(),tilt_deg=math.degrees(math.acos(min(1.,n[2]))),inlier_fraction=float(inside.mean()),residual_rms_m=float(np.sqrt(np.mean((p[inside]@n-d)**2))),status='diagnostic_only_not_verified_extrinsics')

def filter_obstacles(body,floor,near=.2,far=8.):
    p=np.asarray(body);distance=np.linalg.norm(p[:,:2],axis=1)
    finite=np.isfinite(p).all(1);height=finite&(p[:,2]>=floor+.15)&(p[:,2]<=floor+1.5)
    own=(p[:,0]>-.7)&(p[:,0]<-.1)&(np.abs(p[:,1])<.3)&(p[:,2]>-.65)&(p[:,2]<.05)
    keep=height&~own&(distance>=near)&(distance<=far)
    return p[keep],dict(raw=int(len(p)),height_kept=int(height.sum()),self_masked=int((height&own).sum()),near_rejected=int((height&~own&(distance<near)).sum()),kept=int(keep.sum()))

def polar_scan(points,step=math.pi/360,near=.2,far=8.):
    p=np.asarray(points);a=np.arctan2(p[:,1],p[:,0]);d=np.linalg.norm(p[:,:2],axis=1);n=int(round(2*math.pi/step));out=np.full(n,np.inf)
    keep=np.isfinite(d)&(d>=near)&(d<=far);idx=np.floor((a[keep]+math.pi)/step).astype(int)%n
    np.minimum.at(out,idx,d[keep]);return out
