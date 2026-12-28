"""Camera optical +Z forward/+X right; body +X forward/+Y left/+yaw CCW."""
from dataclasses import dataclass
import math
import numpy as np


def follow_state_bounds(width):
    """Feasible optical depth (m) and image coordinate (px) over the horizon."""
    return (0.5, 0.0), (6.0, float(width))


@dataclass(frozen=True)
class Intrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int = 640
    height: int = 480

    def __post_init__(self):
        if not all(math.isfinite(v) for v in (self.fx,self.fy,self.cx,self.cy)) or min(self.fx,self.fy,self.width,self.height)<=0:
            raise ValueError('Invalid camera intrinsics')


def paper_dynamics(state, control, camera):
    """Literal paper Eq.14. These velocities are NOT exposed as SDK commands."""
    z,u=state;v,w=control;q=u-camera.cx
    if z<=0:raise ValueError('Positive optical depth required')
    return np.array([v,q/z*v-(camera.fx+q*q/camera.fx)*w])


def body_dynamics(state, control, camera):
    """Reduced pinhole model in documented body axes; Eq.14 sign adaptation.

    For a stationary target, advancing decreases Z and moves an off-centre
    target farther from the image centre; left yaw moves its image right.
    As in the paper, yaw/depth coupling is omitted. No lateral command model.
    """
    z,u=state;v,w=control;q=u-camera.cx
    if z<=0:raise ValueError('Positive optical depth required')
    return np.array([-v,q/z*v+(camera.fx+q*q/camera.fx)*w])


def project_body(point, camera):
    forward,left=point
    if forward<=0:return None
    return np.array([forward,camera.cx-camera.fx*left/forward])
