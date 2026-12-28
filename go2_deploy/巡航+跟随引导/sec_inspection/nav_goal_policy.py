"""Task policy around native Nav2 goal control; no ROS, I/O or motor writes.

Nav2 DWB owns angular commands and its stateful goal checker owns convergence.
SEC separately verifies the stopped pose, and bounds retries without charging
camera, planning or stationary verification time against actual turning time.
"""
import math

REVISION = 'native_dwb_goal_tasks_20261013'


def observation_key(run_id, goal, patrol=None):
    return (run_id, goal['id'], patrol.lap if patrol else 0,
            patrol.index if patrol else 0)


def observation_due(config, observed, run_id, goal, pose, patrol=None):
    if not config or not pose or observation_key(run_id, goal, patrol) in observed:
        return False
    return (len(pose) == 3 and all(math.isfinite(v) for v in pose)
            and math.hypot(pose[0]-goal['x'], pose[1]-goal['y']) <= .30)


class HeadingBudget:
    """20 s of commanded correction; 60 s wall cap, followed by final verification."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.started = None
        self.last = None
        self.was_turning = False
        self.turning_seconds = 0.

    def start(self, now):
        if self.started is None:
            self.started = now
            self.last = now

    def update(self, now, turning=False):
        if self.started is None:
            return False
        if self.was_turning:
            self.turning_seconds += max(0., now-self.last)
        self.last = now
        self.was_turning = bool(turning)
        return self.turning_seconds >= 20. or now-self.started >= 60.

    def status(self, now):
        return dict(turning_seconds=round(self.turning_seconds, 2),
                    elapsed_seconds=round(now-self.started, 2) if self.started is not None else 0.,
                    turn_limit_seconds=20., wall_limit_seconds=60.)
