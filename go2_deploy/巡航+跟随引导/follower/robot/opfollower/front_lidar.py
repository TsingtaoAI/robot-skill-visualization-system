"""Forward clearance from existing native odom-frame scan geometry; no actuator."""
import math
import numpy as np


def front_summary(ranges,angle_min,step,config):
    r=np.asarray(ranges,dtype=float);angles=angle_min+np.arange(len(r))*step
    valid=np.isfinite(r)&(r>.05)
    observed=valid&(np.abs(angles)<=math.radians(15))
    x=r[valid]*np.cos(angles[valid]);y=r[valid]*np.sin(angles[valid])
    corridor=(x>=config['body_front_m'])&(np.abs(y)<=config['front_half_width_m'])
    nearest=float(np.min(x[corridor])-config['body_front_m']) if corridor.any() else None
    # Compact polar free-space evidence. Missing sectors stay unknown.
    # A minimum return in each 5-degree sector is conservative with respect to
    # measured returns; it is not a guarantee that every ray was observed.
    bins=72;sector_step=2*math.pi/bins
    sector=np.floor((angles[valid]+math.pi)/sector_step).astype(int)%bins
    polar=np.full(bins,np.inf);np.minimum.at(polar,sector,r[valid])
    geometry=dict(angle_min=-math.pi,angle_step=sector_step,
        ranges=[round(float(v),4) if math.isfinite(v) else None for v in polar])
    return dict(front_observed=int(observed.sum())>=3,observed_front_bins=int(observed.sum()),
                front_clearance_m=nearest,observed_bins=int(valid.sum()),geometry=geometry)
