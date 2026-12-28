"""Ordered mission and position-only passage checks; no ROS or motor calls.

References: Nav2 waypoint follower, stateful SimpleGoalChecker and the newer
PositionGoalChecker. Implemented locally for Foxy; this is not a plugin backport.
"""
import math

class PatrolRoute:
    def __init__(self,goals,loop=False):
        if not isinstance(goals,list) or not 2<=len(goals)<=50:raise ValueError('巡航需要 2–50 个航点')
        if type(loop) is not bool:raise ValueError('循环巡航设置无效')
        self.goals=[];seen=set()
        for p in goals:
            if not isinstance(p,dict) or not isinstance(p.get('id'),str) or not isinstance(p.get('name'),str):raise ValueError('巡航航点无效')
            if p['id'] in seen:raise ValueError('巡航顺序中存在重复航点')
            if not all(type(p.get(k)) in (int,float) and math.isfinite(p[k]) for k in ('x','y','yaw')):raise ValueError('航点坐标无效')
            seen.add(p['id']);self.goals.append({k:p[k] for k in ('id','name','x','y','yaw')})
        self.loop=loop;self.index=0;self.lap=1;self.completed=[];self.active=False
    @property
    def final(self):return self.index==len(self.goals)-1
    def goal(self):
        p=dict(self.goals[self.index]);p['position_only']=not self.final
        # DWB receives a useful onward heading, never the intermediate point's
        # saved orientation. SEC switches legs as soon as passage is confirmed.
        if not self.final:
            q=self.goals[self.index+1];p['saved_yaw']=p['yaw']
            p['yaw']=math.atan2(q['y']-p['y'],q['x']-p['x'])
        return p
    def advance(self):
        self.completed.append(self.goals[self.index]['id'])
        if self.final:
            if not self.loop:self.active=False;return False
            self.index=0;self.lap+=1;self.completed=[]
        else:self.index+=1
        return True
    def status(self):
        return dict(active=self.active,index=self.index,total=len(self.goals),lap=self.lap,loop=self.loop,
                    current_name=self.goals[self.index]['name'],position_only=not self.final,
                    completed=list(self.completed),waypoint_ids=[p['id'] for p in self.goals])

class PassageCheck:
    def __init__(self):self.reset()
    def reset(self):self.since=None;self.stamp=None;self.samples=0
    def update(self,pose,goal,path,stamp,now,ready):
        inside=bool(ready and pose and math.hypot(pose[0]-goal['x'],pose[1]-goal['y'])<=.35)
        if inside and path:
            i=min(range(len(path)),key=lambda j:math.hypot(pose[0]-path[j][0],pose[1]-path[j][1]))
            remaining=sum(math.hypot(b[0]-a[0],b[1]-a[1]) for a,b in zip(path[i:-1],path[i+1:]))
            inside=remaining<=.75
        if not inside:self.reset();return False
        if not isinstance(stamp,(float,int)) or not math.isfinite(stamp):self.reset();return False
        if self.stamp is None or stamp>self.stamp:
            if self.since is None:self.since=now
            self.stamp=stamp;self.samples+=1
        return self.samples>=2 and now-self.since>=.2
