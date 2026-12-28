"""Local lateral detours around observed obstacles, no map/AMCL or SDK.

Following supplies v/w. This module chooses a nearby admissible body twist,
including lateral alternatives, using one swept-footprint/free-space test.
Inspired by OP-Follower's separate lateral correction; not its visual VO-APF.
Unknown sectors do not authorize a detour. The source height band still limits
low-object coverage. All dimensions/speeds are explicit commissioning choices.
"""
import math
import numpy as np


class LocalAvoidance:
    def __init__(self,config=None):
        self.side=0
        self.report={}
        self.stop_clearance=(config or {}).get('front_stop_clearance_m',.45)

    def apply(self,command,front,distance,pixel,fx=363.,cx=320.,deadband=.3,prediction=False):
        requested=list(command);self.report=dict(reason='clear',side=0)
        geometry=front.get('geometry') or {}
        clearance=front.get('front_clearance_m')
        # Old recordings/readers lack side observations. Never invent a detour.
        if not geometry:
            if clearance is not None and clearance<=self.stop_clearance:
                self.report=dict(reason='front_obstacle',side=0);return [0.,0.,0.]
            return requested
        space=ObservedSpace(geometry)
        # Keep the original forward stopping distance. A lateral or rotation
        # alternative may still be possible if its whole swept envelope fits.
        close=clearance is not None and clearance<1.2
        def admissible(cmd,detour=False):
            if cmd[0]>0 and clearance is not None and clearance<=self.stop_clearance:return False
            # Preserve normal following when no nearby conflict is detected.
            # Sparse floor sectors must not introduce a second stop gate for
            # normal tracking turns. NEW lateral detours need observed space;
            # known obstacle collisions are checked for every candidate.
            # The visual controller stops turning after alignment. Predicting
            # the dead-zone-compensated SDK yaw unchanged for 1.2s invents a
            # large extra turn and false side-wall collisions at corners.
            span=None if detour else abs(math.atan2(pixel-cx,fx))+.10
            # Occlusion uses the SAME turning collision envelope as visible
            # following. Only translation into new space needs floor evidence.
            return space.permits(cmd,require_observed=detour or (prediction and cmd[0]>0),yaw_span=span)
        if not close and admissible(requested):
            self.side=0;return requested
        if close and requested[0]>0:
            slowed=[min(requested[0],.25),0.,requested[2]]
        else:slowed=requested
        # In a clear swept corridor keep the follower command. Detour only when
        # there is an actual conflict within the near-term swept envelope.
        if admissible(slowed):return slowed
        # Follow a corner by turning toward the person, not by stepping sideways
        # merely because a fast curved trajectory sweeps close to a side wall.
        # Try lower forward speed before stopping translation; yaw sign stays
        # that requested by visual following. No blind search turn is generated.
        if requested[0]>.25:
            slower=[.25,0.,requested[2]]
            if admissible(slower):
                self.report=dict(reason='corner_slow_follow',side=0);return slower
        if requested[2]:
            rates=[requested[2],math.copysign(max(.35,abs(requested[2])*.65),requested[2])]
            for rate in rates:
                turn=[0.,0.,rate]
                if admissible(turn):
                    self.report=dict(reason='corner_turn_only',side=0);return turn
        candidates=[]
        # A sideways escape is only for a measured FRONT obstruction. Failure
        # of a tracking turn or a hole in floor observations is not an obstacle.
        # Use the full straight swept body, not just the centre ray: a box's
        # corner can still block the shoulder after it leaves the centre strip.
        front_blocked=not admissible([min(requested[0],.25),0.,0.])
        if not prediction and requested[0]>0 and front_blocked and distance is not None and .3<distance<6.:
            physical=math.copysign(max(0.,abs(requested[2])-deadband),requested[2])
            for side in (1,-1):
                lateral=.20*side
                # Cancel lateral image drift so the existing yaw controller can
                # keep looking at the selected person while moving sideways.
                rate=physical-lateral/distance*fx/(fx+(pixel-cx)**2/fx)
                rate=max(-.5,min(.5,rate))
                sdk=math.copysign(min(.8,abs(rate)+deadband),rate) if abs(rate)>1e-6 else 0.
                for forward in (min(requested[0],.25),0.):
                    # If rotating would sweep the rear into unknown space, a
                    # pure sidestep can be admissible. Penalize its image drift.
                    for yaw in (sdk,0.):
                        cmd=[forward,lateral,yaw]
                        applied=math.copysign(max(0.,abs(yaw)-deadband),yaw)
                        predicted=pixel+1.2*((pixel-cx)/distance*forward+fx/distance*lateral+
                            (fx+(pixel-cx)**2/fx)*applied)
                        if not 40<=predicted<=600:continue
                        if admissible(cmd,detour=True):
                            score=3*(requested[0]-forward)+abs(yaw-sdk)*.15
                            # Keep the selected passing side while it remains
                            # admissible. Switch only when that side is blocked.
                            score+=2. if self.side and side!=self.side else 0.
                            score+=.01 if side*(pixel-cx)>0 else 0.
                            candidates.append((score,side,cmd))
        if candidates:
            _,self.side,chosen=min(candidates,key=lambda x:x[0])
            self.report=dict(reason='avoiding_left' if self.side>0 else 'avoiding_right',side=self.side)
            return chosen
        self.report=dict(reason='obstacle_no_observed_path',side=0)
        return [0.,0.,0.]


class ObservedSpace:
    """Conservative short-horizon rectangle sweep over coarse polar evidence."""
    def __init__(self,geometry):
        self.step=geometry.get('angle_step');self.start=geometry.get('angle_min')
        values=geometry.get('ranges')
        if (not isinstance(values,list) or len(values)!=72 or
                not isinstance(self.step,(int,float)) or abs(self.step-2*math.pi/72)>1e-6 or
                not isinstance(self.start,(int,float)) or abs(self.start+math.pi)>1e-6):
            raise ValueError('Invalid local obstacle geometry')
        if any(v is not None and (type(v) not in (int,float) or not math.isfinite(v) or v<=.05) for v in values):
            raise ValueError('Invalid local obstacle ranges')
        self.ranges=np.array([np.nan if v is None else v for v in values])
        angles=self.start+(np.arange(72)+.5)*self.step
        # Sample both edges of each measured sector; add body padding in the
        # sweep, rather than assuming a return lies exactly at sector centre.
        a=(angles[:,None]+np.array([-.5,0.,.5])*self.step).reshape(-1)
        obstacle_values=geometry.get('obstacle_ranges',values)
        if (not isinstance(obstacle_values,list) or len(obstacle_values)!=72 or
            any(v is not None and (type(v) not in (int,float) or not math.isfinite(v) or v<=.05) for v in obstacle_values)):
            raise ValueError('Invalid local obstacle returns')
        radii=np.repeat([np.nan if v is None else v for v in obstacle_values],3)
        points=np.column_stack((radii*np.cos(a),radii*np.sin(a)))
        self.points=points[np.isfinite(points).all(axis=1)]
        # Native lidar includes robot returns inside the established 70x60cm
        # standing envelope. Keep the padded swept envelope larger than this.
        self.points=self.points[~((np.abs(self.points[:,0])<.35)&(np.abs(self.points[:,1])<.30))]
        # A robot already inside the preferred padding must still be able to
        # move away. Preserve each return's current body clearance until the
        # normal 8cm margin is recovered; never permit deeper encroachment.
        current=np.maximum(np.abs(self.points[:,0])-.35,np.abs(self.points[:,1])-.30)
        self.required_clearance=np.minimum(.08,np.maximum(0.,current))
        self.half_length=.43;self.half_width=.38
        xs=np.linspace(-self.half_length,self.half_length,17)
        ys=np.linspace(-self.half_width,self.half_width,15)
        self.boundary=np.vstack((np.column_stack((xs,np.full_like(xs,self.half_width))),
            np.column_stack((xs,np.full_like(xs,-self.half_width))),
            np.column_stack((np.full_like(ys,self.half_length),ys)),
            np.column_stack((np.full_like(ys,-self.half_length),ys))))

    def permits(self,command,require_observed=True,yaw_span=None):
        vx,vy,w=command
        if not all(math.isfinite(v) for v in command) or vx<0 or abs(vy)>.200001 or abs(w)>.800001:
            return False
        if not any(command):return True
        # A 1.2s sweep includes nominal .9s travel plus a .3s stopping allowance.
        # Cover both full SDK yaw and the measured dead-zone model. For normal
        # visual turns, stop the predicted rotation at alignment + settling
        # allowance, then continue translating along that heading.
        rates=(w,) if yaw_span is None else (w,math.copysign(max(0.,abs(w)-.3),w))
        for rate,t in ((rate,t) for rate in rates for t in np.linspace(0.,1.2,13)):
            turning=t if yaw_span is None else min(t,yaw_span/max(abs(rate),1e-8))
            yaw=rate*turning;c=math.cos(yaw);s=math.sin(yaw)
            if abs(rate)<1e-6:translation=np.array([vx*turning,vy*turning])
            else:translation=np.array([(vx*s+vy*(c-1))/rate,(vx*(1-c)+vy*s)/rate])
            translation+=(t-turning)*np.array([c*vx-s*vy,s*vx+c*vy])
            rotation=np.array([[c,-s],[s,c]])
            local=(self.points-translation)@rotation
            clearance=np.maximum(np.abs(local[:,0])-.35,np.abs(local[:,1])-.30)
            if np.any(clearance<self.required_clearance-1e-5):
                return False
            if not require_observed:continue
            boundary=self.boundary@rotation.T+translation
            outside=(np.abs(boundary[:,0])>self.half_length+1e-6)|(np.abs(boundary[:,1])>self.half_width+1e-6)
            points=boundary[outside]
            if not len(points):continue
            index=np.floor((np.arctan2(points[:,1],points[:,0])-self.start)/self.step).astype(int)%72
            observed=self.ranges[index]
            if np.any(~np.isfinite(observed)) or np.any(np.linalg.norm(points,axis=1)+.05>=observed):
                return False
        return True
