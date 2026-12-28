"""Stationary AMCL reseed contract; no motion commands or alternative localizer.

The coordinator requests one local search around its pre-drift odometry
prediction. The localization owner independently checks the stopped run before
using AMCL's initialpose interface. Acknowledgement never authorizes movement.
"""
import math
import time
import uuid
from .nav_checks import read, lease_status
from .nav_translation_constraint import MIN_FIT_LOSS, ENFORCE_DIRECTIONAL_GATE


def settled(body, now):
    sport = body.get('sport') or {}
    velocity = sport.get('velocity', [float('inf')]*3)
    return bool(0 <= now-body.get('wall_time', 0) < 1.
                and body.get('ready') and not body.get('remote_active')
                and math.hypot(*velocity[:2]) <= .05
                and abs(sport.get('yaw_speed', float('inf'))) <= .08)


def verified(local, request_id):
    ack = local.get('relocalization') or {}
    if ack.get('id') != request_id or ack.get('state') != 'seeded':
        return False, ack.get('message') if ack.get('id') == request_id else '等待定位进程受理重定位'
    floor = ack['minimum_stamp']
    amcl = local.get('localization') or {}
    alignment = (local.get('resume') or {}).get('alignment') or {}
    profile = alignment.get('translation_constraint') or {}
    stamps = [amcl.get('pose_stamp'), alignment.get('score_scan_stamp'), alignment.get('score_tf_stamp')]
    if (not all(type(v) in (float, int) and math.isfinite(v) and v > floor for v in stamps)
            or stamps[2] < stamps[0]):
        return False, '等待重定位后的新定位与雷达评分'
    loss = profile.get('weakest_fit_loss')
    if not (amcl.get('fresh') and alignment.get('score_fresh') and alignment.get('sensor_ready')):
        return False, '等待重定位后的新鲜定位与雷达数据'
    if ENFORCE_DIRECTIONAL_GATE and not (profile.get('valid') and type(loss) in (float, int)
                                         and math.isfinite(loss) and loss >= MIN_FIT_LOSS):
        return False, '重定位仍存在相似位置，保持停车等待可区分的雷达结构'
    return True, ('重定位后的新观测已通过位置区分检查' if ENFORCE_DIRECTIONAL_GATE
                  else '重定位后的新观测已通过时效检查；方向区分仅作诊断')


def request(mission, predicted_pose):
    """Called only by a stopped CorrectionReview after old action completion."""
    from .live_map import atomic
    if not mission.run_id or not mission.state.get('motion_enabled'):
        return None
    attempts = mission.state.get('relocalization_attempts', 0)
    if attempts >= 2:
        return None
    rid = uuid.uuid4().hex
    value = dict(id=rid, session_id=mission.root.name, run_id=mission.run_id,
                 created_at=time.time(), initial_pose=list(predicted_pose))
    # The owner rechecks zero drive, body, lease, run and stop markers on receipt.
    atomic(mission.root/'RELOCALIZE_NAV.json', value)
    mission.state['relocalization_attempts'] = attempts+1
    mission.event('stationary_relocalization_requested', request=value, attempt=attempts+1)
    return rid


def consume(root, amcl, local):
    """Localization loop only. Never applies expired/stopped/replaced requests."""
    path = root/'RELOCALIZE_NAV.json'
    if not path.exists(): return None
    req = read(path)
    path.unlink(missing_ok=True)
    now, mono = time.time(), time.monotonic()
    nav, drive, body = (read(root/name) for name in ('navigation_status.json', 'drive.json', 'body.json'))
    pose = req.get('initial_pose')
    valid_pose = (isinstance(pose, list) and len(pose) == 3
                  and all(type(v) in (int, float) and math.isfinite(v) for v in pose))
    valid = (valid_pose and req.get('session_id') == root.name and bool(req.get('id'))
             and bool(req.get('run_id')) and req.get('run_id') == nav.get('run_id') == drive.get('run_id')
             and 0 <= now-req.get('created_at', 0) <= 1.5
             and 0 <= now-nav.get('wall_time', 0) < 1.
             and nav.get('motion_enabled') is True
             and drive.get('kind') == 'move' and drive.get('velocity') == [0., 0., 0.]
             and 0 <= mono-drive.get('monotonic', 0) < .4
             and settled(body, now) and req['run_id'] not in body.get('blocked_runs', [])
             and lease_status(read(root/'lease.json'), req['run_id'])['valid']
             and not any((root/name).exists() for name in ('STOP', 'STOP_NAV', 'STOP_GATE', 'SHUTDOWN')))
    current = local.get('map_pose')
    if valid:
        valid = bool(current and math.hypot(pose[0]-current[0], pose[1]-current[1]) <= 2.
                     and abs(math.atan2(math.sin(pose[2]-current[2]), math.cos(pose[2]-current[2]))) <= .7)
    result = dict(id=req.get('id'), run_id=req.get('run_id'), wall_time=now, state='rejected',
                  message='重定位请求过期、任务已停止或未确认静止；保持停车')
    if valid:
        amcl.reseed(pose, xy_std=.30, yaw_std=math.radians(10))
        result.update(state='seeded', initial_pose=pose, minimum_stamp=amcl.minimum_stamp,
                      message='已请求 AMCL 在附近重新定位，等待新观测验证')
    return result
