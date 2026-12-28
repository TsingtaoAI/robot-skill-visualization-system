"""Observed-person polylines. Missing observations never create new waypoints."""
from collections import deque
import math
from statistics import median

class PersonTrail:
    def __init__(self,spacing=.10,max_gap=1.,max_points=2000,median_frames=1):
        self.spacing=spacing;self.max_gap=max_gap;self.max_points=max_points
        self.samples = deque(maxlen=median_frames)
        self.reset(None)

    def reset(self,key):
        self.key=key;self.points=[];self.last=None;self.segment=0;self.length=0.
        self.samples.clear()

    def observe(self,key,stamp,xy):
        if not all(math.isfinite(v) for v in [stamp,*xy]) or len(xy)!=2:raise ValueError('Invalid observation')
        if key!=self.key:self.reset(key)
        if self.samples:
            dt = stamp - self.samples[-1][0]
            if dt <= 0:
                return 'duplicate'
            if dt > self.max_gap:
                self.samples.clear()
        self.samples.append((stamp, tuple(xy)))
        if len(self.samples) < self.samples.maxlen:
            return 'stabilizing'
        if self.samples.maxlen > 1:
            xy = [median(axis) for axis in zip(*(point for _, point in self.samples))]
        if self.last:
            dt=stamp-self.last[0];distance=math.dist(xy,self.last[1])
            if dt>self.max_gap:self.segment+=1
            elif distance>3.*dt+.15:return 'position_jump'
        self.last=(stamp,list(xy))
        last=self.points[-1] if self.points else None
        if last and last['segment']==self.segment and math.dist(last['xy'],xy)<self.spacing:return 'stationary'
        if last and last['segment']==self.segment:self.length+=math.dist(last['xy'],xy)
        self.points.append(dict(stamp=stamp,xy=list(xy),segment=self.segment,arc=self.length))
        if len(self.points)>self.max_points:self.points.pop(0)
        return 'recorded'

    def followable(self,gap_m=1.5,segment=None):
        """Trim by path length, retaining every corner; no path across a gap.

        This is a geometric reference, NOT an obstacle-checked executable path.
        During occlusion callers keep the same segment until its reference ends.
        """
        if gap_m<0 or not math.isfinite(gap_m):raise ValueError('Invalid following gap')
        if not self.points:return []
        segment=self.points[-1]['segment'] if segment is None else segment
        points=[p for p in self.points if p['segment']==segment]
        if len(points)<2:return []
        limit=points[-1]['arc']-gap_m
        if limit<=points[0]['arc']:return []
        out=[points[0]['xy'][:]]
        for a,b in zip(points,points[1:]):
            if b['arc']<=limit:out.append(b['xy'][:]);continue
            f=(limit-a['arc'])/(b['arc']-a['arc'])
            if f>0:out.append([a['xy'][i]+f*(b['xy'][i]-a['xy'][i]) for i in range(2)])
            break
        return out
