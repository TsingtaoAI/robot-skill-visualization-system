"""Short occlusion memory in lidar odom; predictions never become observations.

Only transverse motion is extrapolated: monocular depth changes are too noisy
to justify predicting that a hidden person is moving farther away. Coordinates
are scene-referenced estimates, not a calibrated metric person trajectory.
"""
from collections import deque
import math
import numpy as np
from .trial import finite


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class TargetMotionMemory:
    horizon = 2.0

    def __init__(self, fx, cx):
        self.fx, self.cx = fx, cx
        self.poses = deque(maxlen=80)
        self.samples = deque(maxlen=30)
        self.epoch = None
        self.last = None
        self.mean = self.covariance = self.filter_stamp = None

    def clear(self):
        self.samples.clear()
        self.last = None
        self.mean = self.covariance = self.filter_stamp = None

    def correct(self, stamp, point):
        # OP-Follower IV-B uses a CV KF on [u,Z,du,dZ]. Here we estimate
        # [X,Y,dX,dY] after ego-motion compensation, then project into u,Z.
        # Noise values below are engineering choices, not reported paper values.
        if self.mean is None:
            self.mean = np.array([point[0],point[1],0.,0.])
            self.covariance = np.diag([.0225,.0225,1.,1.])
        else:
            dt = stamp-self.filter_stamp
            transition = np.eye(4);transition[0,2]=transition[1,3]=dt
            noise = np.array([[dt*dt/2,0.],[0.,dt*dt/2],[dt,0.],[0.,dt]])
            mean = transition@self.mean
            covariance = transition@self.covariance@transition.T+noise@noise.T
            measurement_noise = np.eye(2)*.0225
            gain = np.linalg.solve(covariance[:2,:2]+measurement_noise,covariance[:2,:]).T
            self.mean = mean+gain@(np.asarray(point)-mean[:2])
            residual = np.eye(4);residual[:,:2]-=gain
            self.covariance = residual@covariance@residual.T+gain@measurement_noise@gain.T
        self.filter_stamp = stamp

    def update_pose(self, front):
        stamp, pose = front.get('received_monotonic'), front.get('robot_pose')
        if (front.get('state') != 'ready' or not finite(stamp)
                or not isinstance(pose, (list, tuple)) or len(pose) != 4
                or not all(finite(v) for v in pose)):
            return
        value = (stamp, pose[0], pose[1], pose[3])
        if self.poses and stamp <= self.poses[-1][0]:
            return
        if self.poses:
            old = self.poses[-1]
            # A discontinuous odom origin cannot support the saved trajectory.
            if stamp-old[0] > .5 or math.hypot(value[1]-old[1], value[2]-old[2]) > .5:
                self.poses.clear()
                self.clear()
        self.poses.append(value)

    def pose_at(self, stamp):
        if not self.poses:
            return None
        for a, b in zip(self.poses, list(self.poses)[1:]):
            if a[0] <= stamp <= b[0]:
                fraction = (stamp-a[0])/(b[0]-a[0])
                return (a[1]+fraction*(b[1]-a[1]), a[2]+fraction*(b[2]-a[2]),
                        a[3]+fraction*wrap(b[3]-a[3]))
        nearest = min(self.poses, key=lambda p: abs(p[0]-stamp))
        return nearest[1:] if abs(nearest[0]-stamp) <= .2 else None

    def observe(self, stamp, epoch, pixel, distance, forward):
        if epoch != self.epoch:
            self.clear()
            self.epoch = epoch
        if self.last and stamp <= self.last['stamp']:
            return
        pose = self.pose_at(stamp)
        if distance is None or pose is None:
            self.clear()
            return
        if self.last and stamp-self.last['stamp'] > self.horizon:
            self.clear()
        x, y, yaw = pose
        lateral = (self.cx-pixel)*distance/self.fx
        px = x+math.cos(yaw)*distance-math.sin(yaw)*lateral
        py = y+math.sin(yaw)*distance+math.cos(yaw)*lateral
        self.samples.append((stamp, px, py))
        while self.samples and stamp-self.samples[0][0] > .6:
            self.samples.popleft()
        self.correct(stamp,(px,py))
        vx = vy = 0.
        if len(self.samples) >= 3 and stamp-self.samples[0][0] >= .15:
            vx,vy = self.mean[2:]
            bearing = math.atan2(py-y, px-x)
            tangent = max(-1.2, min(1.2, -vx*math.sin(bearing)+vy*math.cos(bearing)))
            vx, vy = -tangent*math.sin(bearing), tangent*math.cos(bearing)
        self.last = dict(stamp=stamp, x=px, y=py, vx=vx, vy=vy,
                         forward=forward > 0., distance=distance)

    def predict(self, now, epoch):
        if not self.last or epoch != self.epoch or not self.poses:
            return None
        age = now-self.last['stamp']
        pose = self.poses[-1]
        if not 0 <= age <= self.horizon or not 0 <= now-pose[0] <= .5:
            return None
        # Decay velocity instead of extending a guessed turn indefinitely.
        travel_time = .7*(1.-math.exp(-age/.7))
        dx = self.last['x']+self.last['vx']*travel_time-pose[1]
        dy = self.last['y']+self.last['vy']*travel_time-pose[2]
        forward = math.cos(pose[3])*dx+math.sin(pose[3])*dy
        lateral = -math.sin(pose[3])*dx+math.cos(pose[3])*dy
        return dict(age_s=age, bearing_rad=math.atan2(lateral, forward),
                    forward_m=forward, lateral_m=lateral,
                    was_walking=self.last['forward'], last_distance_m=self.last['distance'],
                    target_velocity_xy=[self.last['vx'], self.last['vy']],
                    last_observed_monotonic=self.last['stamp'])
