"""OP-Follower Eqs. 6-8: low-rate observations, high-rate CV predictions.

No ROS, robot SDK, velocity output or background processes. Covariances must be
supplied by the caller: the inspected paper does not provide their values.
As explained in the paper, this is sampling-rate bridging, not timestamp-based
transport-delay compensation or out-of-sequence measurement processing.
"""
import numpy as np


class ConstantVelocityPredictor:
    def __init__(self, measurement_variance, acceleration_variance, initial_variance):
        self.r = self._positive(measurement_variance, 2)
        self.q = self._positive(acceleration_variance, 2)
        self.initial_variance = self._positive(initial_variance, 4)
        self.mean = self.covariance = self.stamp = None

    @staticmethod
    def _positive(values, count):
        a = np.asarray(values, dtype=float)
        if a.shape != (count,) or not np.all(np.isfinite(a)) or np.any(a <= 0):
            raise ValueError('Covariance diagonals must be finite and positive')
        return a

    def _advance(self, stamp):
        if not np.isfinite(stamp) or stamp < self.stamp:
            raise ValueError('Prediction/receipt time must be monotonic')
        dt = stamp - self.stamp
        transition = np.eye(4)
        transition[0, 2] = transition[1, 3] = dt
        acceleration = np.array([[dt*dt/2, 0], [0, dt*dt/2], [dt, 0], [0, dt]])
        covariance = transition @ self.covariance @ transition.T
        covariance += acceleration @ np.diag(self.q) @ acceleration.T
        return transition @ self.mean, covariance

    def observe(self, u_px, depth_m, receipt_time):
        z = np.asarray([u_px, depth_m], dtype=float)
        if not np.all(np.isfinite(z)) or depth_m <= 0 or not np.isfinite(receipt_time):
            raise ValueError('Observation must contain finite pixel, positive depth and receipt time')
        if self.mean is None:
            self.mean = np.array([u_px, depth_m, 0., 0.])
            self.covariance = np.diag(self.initial_variance)
        else:
            mean, covariance = self._advance(receipt_time)
            h = np.eye(2, 4)
            r = np.diag(self.r)
            innovation = h @ covariance @ h.T + r
            gain = np.linalg.solve(innovation, h @ covariance).T
            self.mean = mean + gain @ (z - h @ mean)
            residual = np.eye(4) - gain @ h
            self.covariance = residual @ covariance @ residual.T + gain @ r @ gain.T
        self.stamp = receipt_time

    def predict(self, control_time):
        if self.mean is None:
            raise ValueError('No observation has initialized the predictor')
        mean, covariance = self._advance(control_time)
        return dict(state=mean, covariance=covariance, last_observation_time=self.stamp,
                    prediction_age_s=control_time-self.stamp)
