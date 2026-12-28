"""Offline control boundary: returns vectors, with no robot/ROS/network output."""
import math
import numpy as np
from cv_predictor import ConstantVelocityPredictor
from opfollower.avoidance import blend_avoidance


def paper_predictor():
    # Reproduction choices; the paper does not specify these covariances.
    return ConstantVelocityPredictor([1.,.0001],[100.,.1],[4.,.01,100.,1.])


class FollowController:
    def __init__(self,solver,observation_lease_s=.6):
        self.solver=solver;self.lease=observation_lease_s
        self.target_id=None;self.last_capture=None;self.expired=False
        self.predictor=paper_predictor()

    def select(self,target_id):
        if target_id!=self.target_id:
            self.target_id=target_id;self.last_capture=None
            self.predictor=paper_predictor();self.solver.reset()

    def observe(self,target_id,u_px,depth_m,capture_time,receipt_time):
        if self.target_id is None or target_id!=self.target_id:return False
        if depth_m is None:return False # RGB boxes must not manufacture depth.
        values=(u_px,depth_m,capture_time,receipt_time)
        if not all(math.isfinite(v) for v in values) or depth_m<=0:return False
        if not 0<=receipt_time-capture_time<=self.lease:return False
        if self.last_capture is not None and capture_time<=self.last_capture:return False
        if self.expired:
            self.predictor=paper_predictor();self.expired=False
        self.predictor.observe(u_px,depth_m,receipt_time)
        self.last_capture=capture_time
        return True

    def tick(self,now,obstacles=()):
        age=None if self.last_capture is None else now-self.last_capture
        if age is None or not 0<=age<=self.lease:
            if not self.expired:self.solver.reset();self.expired=True
            return dict(ok=False,reason='no_fresh_metric_target',command=np.zeros(3),age_s=age)
        prediction=self.predictor.predict(now)['state']
        if prediction[1]<=0:
            return dict(ok=False,reason='invalid_depth_prediction',command=np.zeros(3),age_s=age)
        result=self.solver.solve([prediction[1],prediction[0]])
        if not result['ok']:return dict(result,reason='solver_failed',age_s=age)
        mixed=blend_avoidance(result['command'],obstacles)
        self.solver.previous=mixed['command'][[0,2]].copy()
        return dict(result,command=mixed['command'],reason='tracking',age_s=age,avoidance=mixed)
