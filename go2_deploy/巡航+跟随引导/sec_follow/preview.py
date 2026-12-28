"""Pure camera-relative follow proposal; no robot, ROS, files, network or timers.

Input is a public PersonService status snapshot. Existing identity logic remains
the sole source of target confirmation. Output must NEVER be sent to an actuator:
camera extrinsics, clearance, body readiness and operator ownership are absent.
"""
import math

DESIRED_DEPTH_M = 2.0
DEPTH_BAND_M = .20
MAX_AGE_MS = 350.0
MAX_DEPTH_M = 4.0
ANGLE_DEADBAND_DEG = 5.0
ROTATE_ONLY_DEG = 15.0
MAX_FORWARD_MPS = .15
MAX_YAW_RPS = .25


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def evaluate(status, enabled=False):
    """An instantaneous proposal, not a time-integrated controller or permission."""
    result = dict(enabled=bool(enabled), mode='preview_only', executable=False,
                  motion_enabled=False, state='disabled', reason='跟随预演未开启',
                  proposed_forward_mps=0., proposed_yaw_rps=0.,
                  frame_id=None, age_ms=None, valid_for_ms=0.,
                  desired_depth_m=DESIRED_DEPTH_M, distance_m=None, bearing_deg=None,
                  coordinate_frame='camera_forward_assumption',
                  distance_semantics='torso_median_optical_depth',
                  deployment_gate='not_calibrated_or_clearance_checked')

    def stop(state, reason):
        result.update(state=state, reason=reason)
        return result

    if not enabled:
        return result
    if (status.get('phase') != 'running' or status.get('fresh') is not True
            or not isinstance(status.get('frame'), dict)):
        return stop('waiting', '没有新鲜画面，建议停车')
    frame = status['frame']
    age, request = status.get('age_ms'), frame.get('request_ms')
    if not number(age) or not number(request) or min(age, request) < 0:
        return stop('invalid_observation', '画面时效无效，建议停车')
    total_age = age + request
    result.update(age_ms=total_age, frame_id=frame.get('frame_id'))
    if not isinstance(result['frame_id'], str) or not result['frame_id']:
        return stop('invalid_observation', '画面标识无效，建议停车')
    if total_age >= MAX_AGE_MS:
        return stop('stale', '画面可供查看，但超过跟随预演时效，建议停车')
    result['valid_for_ms'] = MAX_AGE_MS - total_age
    target, identity = status.get('target'), frame.get('identity')
    if (status.get('identity_matching') is not True or not isinstance(target, dict)
            or not target.get('id') or not isinstance(identity, dict)
            or identity.get('state') != 'matched'):
        return stop('unconfirmed', '目标尚未确认或出现歧义，建议停车')
    target_id = identity.get('target_detection_id')
    detections = frame.get('detections')
    if type(target_id) is not int or not isinstance(detections, list):
        return stop('invalid_observation', '目标与当前画面不对应，建议停车')
    selected = [d for d in detections if isinstance(d, dict)
                and type(d.get('id')) is int and d['id'] == target_id]
    if len(selected) != 1:
        return stop('invalid_observation', '目标与当前画面不唯一，建议停车')
    detection = selected[0]
    depth, bearing = detection.get('distance_m'), detection.get('bearing_deg')
    if not number(depth) or not .3 <= depth <= 8.:
        return stop('invalid_distance', '目标深度无效，建议停车')
    if not number(bearing) or abs(bearing) >= 90.:
        return stop('invalid_observation', '目标偏角无效，建议停车')
    result.update(distance_m=depth, bearing_deg=bearing)
    if depth < DESIRED_DEPTH_M - DEPTH_BAND_M:
        return stop('too_close', '目标太近，建议停车；不倒退')
    if depth > MAX_DEPTH_M:
        return stop('out_of_range', '目标超出首轮实验距离，建议停车')
    # RealSense optical bearing is right-positive; robot yaw convention is
    # left-positive ONLY after validating the camera mounting and body axes.
    yaw = (-math.copysign(min(MAX_YAW_RPS,
                             .8 * math.radians(abs(bearing)-ANGLE_DEADBAND_DEG)), bearing)
           if abs(bearing) > ANGLE_DEADBAND_DEG else 0.)
    if abs(bearing) >= ROTATE_ONLY_DEG:
        state = 'turn_right' if bearing > 0 else 'turn_left'
        result.update(state=state, proposed_yaw_rps=yaw,
                      reason='建议原地右转' if bearing > 0 else '建议原地左转')
    elif depth > DESIRED_DEPTH_M + DEPTH_BAND_M:
        result.update(state='advance', proposed_forward_mps=min(
            MAX_FORWARD_MPS, .3 * (depth-DESIRED_DEPTH_M-DEPTH_BAND_M)),
            proposed_yaw_rps=yaw, reason='建议缓慢前进，保持目标在画面中央')
    elif yaw:
        result.update(state='turn_right' if yaw < 0 else 'turn_left',
                      proposed_yaw_rps=yaw, reason='距离合适，建议轻微调整朝向')
    else:
        result.update(state='hold', reason='距离和方向合适，建议停车')
    return result
