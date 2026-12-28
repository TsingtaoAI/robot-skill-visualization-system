"""Bounded scene-change tracking; no pose rewriting, ROS or motor API.

Nav2 separates localization observations from obstacle marking. The time,
distance and innovation limits here are SEC policy, NOT upstream defaults.
Only an already localized moving task can use this bridge. Startup, arrival,
panorama and recovery acquisition retain their original geometry checks.
"""
import math

POLICY = 'sensor_score_separation_20261028'


def sensor_evidence(check, fresh, graph_loaded):
    """Initial acceptance stays strict; transport freshness is independent of score."""
    result = dict(check)
    available = bool(fresh and graph_loaded)
    result['sensor_ready'] = available
    result['scan_ready'] = bool(check.get('ready') and available
                               and check.get('score_fresh', False)
                               and check.get('points', 0) >= 60)
    return result


def valid_pose(value):
    return (isinstance(value, (list, tuple)) and len(value) == 3
            and all(type(x) in (int, float) and math.isfinite(x) for x in value))


def recovery_standstill(body, active, wall_now):
    """Only fresh, finite measured velocity can exempt recovery waiting."""
    if not active or not isinstance(body, dict):
        return False
    stamp = body.get('wall_time')
    sport = body.get('sport')
    if (type(stamp) not in (int, float) or not math.isfinite(stamp)
            or not 0. <= wall_now-stamp < 1. or not isinstance(sport, dict)):
        return False
    velocity, yaw = sport.get('velocity'), sport.get('yaw_speed')
    if (not isinstance(velocity, (list, tuple)) or len(velocity) < 2
            or any(type(v) not in (int, float) or not math.isfinite(v)
                   for v in [*velocity[:2], yaw])):
        return False
    return math.hypot(*velocity[:2]) <= .05 and abs(yaw) <= .08
