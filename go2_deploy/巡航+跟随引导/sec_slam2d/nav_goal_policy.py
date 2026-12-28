"""Task policy around native Nav2 goal control; no ROS, I/O or motor writes.

DWB follows paths. Nav2 Spin handles stopped terminal heading; SEC verifies
position and heading after settling. Optional observation precedes final heading.
"""
import math

REVISION = 'native_spin_review_20261013'


def observation_key(run_id, goal, patrol=None):
    return (run_id, goal['id'], patrol.lap if patrol else 0,
            patrol.index if patrol else 0)


def observation_due(config, observed, run_id, goal, pose, patrol=None):
    if not config or not pose or observation_key(run_id, goal, patrol) in observed:
        return False
    return (len(pose) == 3 and all(math.isfinite(v) for v in pose)
            and math.hypot(pose[0]-goal['x'], pose[1]-goal['y']) <= .30)
