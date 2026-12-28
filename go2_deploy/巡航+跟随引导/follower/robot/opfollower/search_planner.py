"""Reachable viewpoints on a partial map. No ROS, SDK or visual fake boxes."""
import heapq
import math
import cv2
import numpy as np


class LocalGrid:
    def __init__(self,snapshot):
        self.res=float(snapshot['resolution']);self.origin=np.asarray(snapshot['origin'],dtype=float)
        self.data=np.asarray(snapshot['data'],dtype=np.int16).reshape(snapshot['height'],snapshot['width'])
        self.free=self.data==0
        self.clearance=cv2.distanceTransform(np.pad(self.free.astype(np.uint8),1),cv2.DIST_L2,5)[1:-1,1:-1]*self.res
        self.walkable=self.free&(self.clearance>=.38)
        self.epoch=snapshot['epoch']

    def cell(self,point):return tuple(np.floor((np.asarray(point)-self.origin)/self.res).astype(int))
    def world(self,cell):return (self.origin+(np.asarray(cell)+.5)*self.res).tolist()
    def inside(self,cell):return 0<=cell[0]<self.data.shape[1] and 0<=cell[1]<self.data.shape[0]

    def visible(self,a,b):
        delta=np.asarray(b)-a;n=max(2,int(np.linalg.norm(delta)/self.res*2)+1)
        for t in np.linspace(0,1,n):
            x,y=self.cell(np.asarray(a)+delta*t)
            if not self.inside((x,y)) or self.data[y,x]!=0:return False
        return True

    def footprint_free(self,point,yaw):
        xx,yy=np.meshgrid(np.linspace(-.43,.43,int(math.ceil(.86/(self.res/2)))+1),
                         np.linspace(-.38,.38,int(math.ceil(.76/(self.res/2)))+1))
        c,s=math.cos(yaw),math.sin(yaw)
        coords=np.column_stack((c*xx.ravel()-s*yy.ravel(),s*xx.ravel()+c*yy.ravel()))+point
        cells=np.floor((coords-self.origin)/self.res).astype(int)
        if not ((cells>=0).all() and (cells[:,0]<self.data.shape[1]).all() and (cells[:,1]<self.data.shape[0]).all()):return False
        return bool((self.data[cells[:,1],cells[:,0]]==0).all())

    def distances(self,start):
        root=self.cell(start);dist=np.full(self.data.shape,np.inf);parents={}
        if not self.inside(root) or not self.walkable[root[1],root[0]]:return dist,parents
        dist[root[1],root[0]]=0.;queue=[(0.,root)]
        while queue:
            cost,(x,y)=heapq.heappop(queue)
            if cost>dist[y,x]:continue
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                q=(x+dx,y+dy)
                if not self.inside(q) or not self.walkable[q[1],q[0]]:continue
                if dx and dy and (not self.walkable[y,q[0]] or not self.walkable[q[1],x]):continue
                step=math.hypot(dx,dy)*self.res*(1.+.08/max(.1,self.clearance[q[1],q[0]]))
                new=cost+step
                if new<dist[q[1],q[0]]:
                    dist[q[1],q[0]]=new;parents[q]=(x,y);heapq.heappush(queue,(new,q))
        return dist,parents

    def path(self,parents,start,goal):
        root=self.cell(start);q=tuple(goal);path=[q]
        while q!=root:
            if q not in parents:return []
            q=parents[q];path.append(q)
        return [self.world(c) for c in reversed(path)]


class ViewpointPlanner:
    def __init__(self):self.goal=None;self.look_at=None;self.visited=[];self.epoch=None

    def plan(self,grid,robot,last_target,direction=(0.,0.),search=False,follow_goal=None):
        if grid.epoch!=self.epoch:self.goal=None;self.visited=[];self.epoch=grid.epoch
        dist,parents=grid.distances(robot[:2]);reachable=np.isfinite(dist)
        if not reachable.any():return dict(state='no_route',path=[])
        if search and self.goal is not None:
            cell=grid.cell(self.goal)
            yaw=math.atan2(self.look_at[1]-self.goal[1],self.look_at[0]-self.goal[0])
            heading_error=abs(math.atan2(math.sin(yaw-robot[2]),math.cos(yaw-robot[2])))
            # A viewpoint is a pose, not merely a location. Let Nav2 finish
            # looking around the corner before selecting another frontier.
            if math.dist(robot[:2],self.goal)<.2 and heading_error<.12:
                self.visited.append(self.goal);self.goal=None
            elif grid.inside(cell) and reachable[cell[1],cell[0]]:
                return dict(state='searching_corner',goal=self.goal,look_at=self.look_at,path=grid.path(parents,robot[:2],cell))
            else:self.goal=None
        ys,xs=np.where(reachable);world=grid.origin+(np.column_stack((xs,ys))+.5)*grid.res
        target=np.asarray(last_target);toward=np.asarray(direction,dtype=float)
        if np.linalg.norm(toward)<.15:toward=target-np.asarray(robot[:2])
        norm=np.linalg.norm(toward);toward=toward/max(norm,1e-6)
        if not search:
            # Choose an actual reachable standing point behind the person. The
            # routed distance, rather than the straight chord, determines travel.
            desired=target-toward*2.5 if follow_goal is None else np.asarray(follow_goal)
            scores=np.linalg.norm(world-desired,axis=1)+.08*dist[ys,xs]
            order=np.argsort(scores)
            for i in order[:100]:
                p=world[i];yaw=math.atan2(target[1]-p[1],target[0]-p[0])
                if grid.footprint_free(p,yaw):
                    self.goal=None;self.visited=[]
                    return dict(state='following_path',goal=p.tolist(),path=grid.path(parents,robot[:2],(xs[i],ys[i])),look_at=target.tolist())
            return dict(state='no_route',path=[])
        # Frontiers are boundaries of real observed ground and unknown cells.
        unknown=(grid.data<0).astype(np.uint8)
        frontier=grid.free&(cv2.dilate(unknown,np.ones((3,3),np.uint8))>0)
        # Do not explore the rolling map border merely to improve coverage.
        frontier[:2]=False;frontier[-2:]=False;frontier[:,:2]=False;frontier[:,-2:]=False
        count,labels,stats,centers=cv2.connectedComponentsWithStats(frontier.astype(np.uint8),8)
        candidates=[]
        for label in range(1,count):
            if stats[label,cv2.CC_STAT_AREA]<max(3,int(.35/grid.res)):continue
            fy,fx=np.where(labels==label)
            # A long frontier can contain an L-corner and a remote boundary;
            # sample along it, retaining free-side approach poses only.
            for k in range(0,len(fx),max(1,len(fx)//12)):
                f=np.asarray(grid.world((fx[k],fy[k])))
                near=np.linalg.norm(world-f,axis=1)
                eligible=np.where((near>=.45)&(near<=1.3)&(dist[ys,xs]>.5)&(dist[ys,xs]<6.))[0]
                if not len(eligible):continue
                for i in eligible[np.argsort(near[eligible])[:6]]:
                    p=world[i];yaw=math.atan2(f[1]-p[1],f[0]-p[0])
                    if any(math.dist(p,v)<.6 for v in self.visited):continue
                    if not grid.footprint_free(p,yaw) or not grid.visible(p,f):continue
                    progress=float(np.dot(f-target,toward))
                    delta=f-target;cross=abs(float(toward[0]*delta[1]-toward[1]*delta[0]))
                    score=-np.linalg.norm(f-target)-.25*cross+.65*progress-.20*dist[ys[i],xs[i]]
                    candidates.append((float(score),p.tolist(),f.tolist(),(int(xs[i]),int(ys[i])),label));break
        if not candidates:return dict(state='search_exhausted',path=[])
        candidates.sort(key=lambda c:c[0],reverse=True);best=candidates[0]
        # Do not arbitrarily choose a branch when two distinct exits have the
        # same evidence. This is a search outcome, not an extra motion veto.
        for other in candidates[1:]:
            if best[4]==other[4]:continue
            # Branch ambiguity is measured where the person disappeared,
            # not at a robot several metres back down the same corridor.
            a=np.asarray(best[2])-target;b=np.asarray(other[2])-target
            angle=math.acos(np.clip(np.dot(a,b)/max(1e-6,np.linalg.norm(a)*np.linalg.norm(b)),-1,1))
            if angle>1.1 and abs(best[0]-other[0])<.15:
                return dict(state='search_ambiguous',path=[],candidates=[best[2],other[2]])
        self.goal=best[1];self.look_at=best[2]
        return dict(state='searching_corner',goal=best[1],look_at=best[2],
                    path=grid.path(parents,robot[:2],best[3]),score=best[0])
