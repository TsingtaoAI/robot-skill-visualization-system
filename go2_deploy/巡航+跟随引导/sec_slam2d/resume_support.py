"""Geometry checks against the immutable parent grid during continuation."""
import math
import numpy as np
from scipy.ndimage import distance_transform_edt


def compose(tf, pose):
    c,s=math.cos(tf[2]),math.sin(tf[2])
    return [tf[0]+c*pose[0]-s*pose[1],tf[1]+s*pose[0]+c*pose[1],
            math.atan2(math.sin(tf[2]+pose[2]),math.cos(tf[2]+pose[2]))]


def graph_config(config, source, pose, localization):
    cfg=dict(config)
    cfg.update(map_file_name=str(source/'slam_graph'),map_start_pose=[float(v) for v in pose],
               mode='localization' if localization else 'mapping')
    cfg.pop('map_start_at_dock',None)
    if localization:cfg.update(throttle_scans=1,minimum_time_interval=.1,minimum_travel_distance=0.)
    return cfg


class Alignment:
    def __init__(self, grid):
        self.grid=grid
        a=np.asarray(grid['data']).reshape(grid['h'],grid['w'])
        if not np.any(a>=65):raise ValueError('Parent map contains no walls')
        self.distance=distance_transform_edt(a<65)*grid['resolution']
    def project(self, xy, pose):
        p=np.asarray(xy,dtype=float).reshape(-1,2);p=p[np.all(np.isfinite(p),axis=1)]
        c,s=math.cos(pose[2]),math.sin(pose[2]);delta=p@np.array([[c,s],[-s,c]]);world=delta+pose[:2]
        g=self.grid;cells=np.floor((world-g['origin'])/g['resolution']).astype(int)
        valid=(cells[:,0]>=0)&(cells[:,0]<g['w'])&(cells[:,1]>=0)&(cells[:,1]<g['h'])
        distances=np.full(len(p),10.);distances[valid]=self.distance[cells[valid,1],cells[valid,0]]
        return p,delta,world,cells,valid,distances

    @staticmethod
    def summarize(world, distances):
        n=len(distances)
        if not n:return dict(ready=False,points=0,ratio=0.,median_m=None,xy=[])
        ratio=float(np.mean(distances<=.20));median=float(np.median(distances))
        return dict(ready=n>=60 and ratio>=.65 and median<=.15,
                    points=n,ratio=ratio,median_m=median,xy=world[::2].round(3).tolist())

    def evaluate(self, xy, pose):
        _,_,world,_,_,distances=self.project(xy,pose)
        return self.summarize(world,distances)
