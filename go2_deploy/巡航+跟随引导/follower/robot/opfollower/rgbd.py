"""Metric RGB-D observation; the old monocular scale is never used here."""
import json,math,struct,subprocess
from pathlib import Path
import numpy as np
from .onboard import read_exact,close_process,native_env

class RGBDSource:
    def __init__(self,root,serial):
        self.proc=None;self.sequence=-1
        self.proc=subprocess.Popen([str(Path(root)/'native/rgbd_capture'),serial,
            '/home/unitree/nav_thesis_sec/person_runtime/camera.lock'],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,env=native_env(),bufsize=0)

    def read(self):
        self.proc.stdin.write(b'next\n')
        m,c,d=struct.unpack('<III',read_exact(self.proc.stdout,12,8))
        if not (0<m<8192 and c==640*480*3 and d==640*480*2):raise ValueError('Invalid RGB-D packet')
        meta=json.loads(read_exact(self.proc.stdout,m))
        color=np.frombuffer(read_exact(self.proc.stdout,c),np.uint8).reshape(480,640,3).copy()
        depth=np.frombuffer(read_exact(self.proc.stdout,d),'<u2').reshape(480,640)
        if meta['version']!=1 or meta['sequence']<=self.sequence:raise ValueError('RGB-D sequence did not advance')
        self.sequence=meta['sequence']
        return meta,color,depth

    def close(self):
        close_process(self.proc);self.proc=None

def torso_depth(depth, box, scale):
    """Measure the visible torso in aligned depth, without requiring a planar body."""
    x1,y1,x2,y2=map(float,box)
    if not all(math.isfinite(v) for v in box) or x2<=x1 or y2<=y1:raise ValueError('Invalid person box')
    height, width = depth.shape
    scale=float(scale)
    if not math.isfinite(scale) or scale<=0:raise ValueError('Invalid scale')
    xa=max(0,int(x1+.3*(x2-x1)));xb=min(width,int(x1+.7*(x2-x1)))
    ya=max(0,int(y1+.2*(y2-y1)));yb=min(height,int(y1+.6*(y2-y1)))
    if xa>=xb or ya>=yb:return dict(valid=False,reason='empty_torso')
    z=depth[ya:yb:2,xa:xb:2].astype(float).ravel()*scale
    valid=z[np.isfinite(z)&(z>.25)&(z<8)]
    if len(valid)<24 or len(valid)<.25*len(z):return dict(valid=False,reason='sparse_depth')
    median=float(np.median(valid));near,far=np.percentile(valid,[20,80]);spread=float(far-near)
    reason = 'aligned_torso_depth'
    u=(x1+x2)/2;v=y1+.4*(y2-y1)
    if spread>max(.35,.15*median):
        # Broad boxes can include background beside a moving person's torso.
        # Recover only from a dense, coherent central patch, never a nearest pixel.
        xa=max(0,int(x1+.40*(x2-x1)));xb=min(width,int(x1+.60*(x2-x1)))
        ya=max(0,int(y1+.30*(y2-y1)));yb=min(height,int(y1+.50*(y2-y1)))
        z=depth[ya:yb:2,xa:xb:2].astype(float)*scale
        valid=z[(z>.25)&(z<8)]
        if len(valid)<24 or len(valid)<.45*z.size:return dict(valid=False,reason='mixed_depth')
        median=float(np.median(valid));spread=float(np.percentile(valid,90)-np.percentile(valid,10))
        if median-near>max(.35,.15*median) or spread>max(.18,.08*median) or len(valid)<.65*z.size:
            import cv2
            # Mixed depths can still contain a connected torso surface.
            # A few near pixels or alternating depth strips cannot supply one.
            anchor=float(np.percentile(valid,20))
            mask=((z>.25)&(z<8)&(np.abs(z-anchor)<=max(.12,.06*anchor))).astype(np.uint8)
            _,labels,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
            if len(stats)<2:return dict(valid=False,reason='mixed_depth')
            component=1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))
            left,_,width,height,area=stats[component]
            rows,cols=z.shape
            if (area<max(24,.25*z.size) or height<.45*rows or left>.7*cols or left+width<.3*cols
                    or anchor-near>max(.35,.15*anchor)):
                return dict(valid=False,reason='mixed_depth')
            ys,xs=np.where(labels==component)
            valid=z[ys,xs]
            median=float(np.median(valid));spread=float(np.percentile(valid,90)-np.percentile(valid,10))
            u=xa+2*float(np.median(xs));v=ya+2*float(np.median(ys))
            reason='aligned_torso_foreground_depth'
        else:
            reason='aligned_torso_center_depth'
    return dict(valid=True, reason=reason, sample_px=(u, v), optical_depth_m=median,
                spread_m=spread, valid_fraction=len(valid)/z.size)


def torso_position(depth,box,meta):
    """Project the measured torso into the camera coordinate frame."""
    if depth.shape!=(meta['height'],meta['width']):raise ValueError('Unaligned depth')
    measurement = torso_depth(depth, box, meta['depth_scale'])
    if not measurement['valid']:
        return measurement
    x1,y1,x2,y2=map(float,box)
    u,v = measurement.pop('sample_px')
    median = measurement['optical_depth_m']
    # Work in color-camera coordinates; aligned depth uses color intrinsics.
    k=np.array([[meta['fx'],0,meta['cx']],[0,meta['fy'],meta['cy']],[0,0,1]],float)
    if not np.isfinite(k).all() or min(meta['fx'],meta['fy'])<=0:raise ValueError('Invalid intrinsics')
    if meta['distortion']==0 or all(c==0 for c in meta.get('coeffs',[])) and len(meta.get('coeffs',[]))==5:
        ray=np.array([(u-meta['cx'])/meta['fx'],(v-meta['cy'])/meta['fy']])
    elif meta['distortion']==4: # librealsense Brown-Conrady
        import cv2
        ray=cv2.undistortPoints(np.array([[[u,v]]],float),k,np.array(meta['coeffs'],float))[0,0]
    else:return dict(valid=False,reason='unsupported_distortion')
    # A cropped silhouette can give a usable depth while shifting the box
    # center away from the person. Keep the distance but skip that route point.
    edge_margin = 5
    clipped = (
        x1 <= edge_margin or x2 >= meta['width'] - edge_margin
        or (y1 <= edge_margin and y2 >= meta['height'] - edge_margin)
    )
    return dict(measurement, optical_xyz=[float(ray[0]*median),float(ray[1]*median),median],
                clipped=clipped)

def camera_mount_rotation(extrinsic):
    """Rotate camera forward/left/up into base_link using yaw, pitch, roll."""
    roll = extrinsic.get('roll_rad', 0.)
    pitch = extrinsic.get('pitch_rad', 0.)
    yaw = extrinsic['yaw_rad']
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        np.array([[cy, -sy, 0.], [sy, cy, 0.], [0., 0., 1.]])
        @ np.array([[cp, 0., sp], [0., 1., 0.], [-sp, 0., cp]])
        @ np.array([[1., 0., 0.], [0., cr, -sr], [0., sr, cr]])
    )


def world_position(optical_xyz, pose, extrinsic):
    """Return odom XY. Pose starts with x, y, yaw and may include an xyzw quaternion."""
    right, down, forward = optical_xyz
    body = camera_mount_rotation(extrinsic) @ [forward, -right, -down]
    body += [extrinsic['forward_m'], extrinsic['left_m'], extrinsic.get('up_m', 0.)]
    x, y, yaw = pose[:3]
    if len(pose) == 7:
        axis = np.asarray(pose[3:6])
        twice_cross = 2. * np.cross(axis, body)
        offset = body + pose[6] * twice_cross + np.cross(axis, twice_cross)
        return [float(x + offset[0]), float(y + offset[1])]
    c, s = math.cos(yaw), math.sin(yaw)
    return [float(x + c * body[0] - s * body[1]), float(y + s * body[0] + c * body[1])]
