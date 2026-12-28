"""Reception-only stationary turn plan; execution stays in Nav2 TerminalSpin."""
import math
import uuid


def turn_plan(local, revision, now):
    pose = local.get('map_pose')
    if (not isinstance(pose, (list, tuple)) or len(pose) != 3
            or not all(type(x) in (int, float) and math.isfinite(x) for x in pose)
            or type(revision) is not int or revision < 0):
        raise ValueError('转身需要有效地图位姿与航点版本')
    yaw = (pose[2] + 2*math.pi) % (2*math.pi) - math.pi
    return dict(id=uuid.uuid4().hex, revision=revision, created=now,
                start=list(pose), turn_only=True, path=None,
                goal=dict(id='reception_turn', name='接待原地转身',
                          x=pose[0], y=pose[1], yaw=yaw))
