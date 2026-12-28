"""Paper Eqs.9-13. Gains and tangent selection are explicit reproduction choices."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Obstacle:
    xy: tuple
    relative_velocity: tuple = (0.,0.)


def blend_avoidance(attractive, obstacles, influence_m=1.2, repulsion_gain=.20,
                    approach_gain=1., tangent_gain=.15, sigmoid_gain=8., limits=(.8,.3,.8)):
    att=np.asarray(attractive,dtype=float)
    if att.shape!=(3,) or not np.all(np.isfinite(att)):raise ValueError('Invalid attractive command')
    force=np.zeros(2);closest=float('inf')
    for obs in obstacles:
        xy=np.asarray(obs.xy,dtype=float);vel=np.asarray(obs.relative_velocity,dtype=float)
        if xy.shape!=(2,) or vel.shape!=(2,) or not np.all(np.isfinite([xy,vel])):raise ValueError('Invalid obstacle')
        rho=float(np.linalg.norm(xy));closest=min(closest,rho)
        if rho>=influence_m:continue
        if rho<.05:return dict(command=np.zeros(3),weight=1.,nearest_m=rho,reason='obstacle_at_origin')
        radial=-xy/rho;approach=max(0.,float(-np.dot(xy/rho,vel)))
        tangent=np.array([-radial[1],radial[0]])
        # Consistent side choice away from the obstacle's lateral position.
        desired_side=-1. if xy[1]>=0 else 1.
        if tangent[1]*desired_side<0:tangent=-tangent
        force+=repulsion_gain*(1/rho-1/influence_m)/rho**2*(1+approach_gain*approach)*radial
        force+=tangent_gain*approach/rho*tangent
    if not obstacles:return dict(command=att.copy(),weight=0.,nearest_m=None,reason='clear')
    weight=1/(1+math.exp(np.clip(sigmoid_gain*(closest-influence_m),-60,60)))
    cmd=(1-weight)*att+weight*np.array([force[0],force[1],0.])
    # Prototype permits forward/side-step/yaw, never commands blind reversing.
    cmd=np.clip(cmd,[0.,-limits[1],-limits[2]],limits)
    return dict(command=cmd,weight=float(weight),nearest_m=closest,reason='dynamic_apf')
