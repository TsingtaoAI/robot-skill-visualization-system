"""Hardware-feasible Nav2 twist with a full-body sweep on the same local map."""
import math
import numpy as np


def feasible_twist(command, maximum_speed=.45, maximum_yaw=.5):
    v,vy,w=command
    if not all(math.isfinite(x) for x in command) or v<0 or abs(vy)>1e-6:
        return [0.,0.,0.]
    scale=min(1.,maximum_speed/max(v,1e-9),maximum_yaw/max(abs(w),1e-9))
    v*=scale;w*=scale
    # Never raise a collision-checked speed to overcome the gait deadband.
    return [v if v>=.2 else 0.,0.,w if abs(w)>.02 else 0.]


def sweep_free(grid,pose,command,horizon=1.2):
    v,_,w=command;x,y,_,yaw=pose
    # Include pure rotation: Foxy's stock RPP only checks an inscribed circle.
    steps=max(1,int(math.ceil((abs(v)+.58*abs(w))*horizon/(grid.res/2))))
    for t in np.linspace(0,horizon,steps+1):
        if abs(w)>1e-6:
            px=x+v/w*(math.sin(yaw+w*t)-math.sin(yaw))
            py=y-v/w*(math.cos(yaw+w*t)-math.cos(yaw))
        else:px=x+v*math.cos(yaw)*t;py=y+v*math.sin(yaw)*t
        if not grid.footprint_free([px,py],yaw+w*t):return False
    return True
