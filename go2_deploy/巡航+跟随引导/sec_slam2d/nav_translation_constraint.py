"""Directional scan/map ambiguity diagnostic, not an alternative localizer.

Evaluate nearby translations with the existing distance field, fixed yaw and
fixed retained observations. Scores are heuristic evidence, not probabilities.
This never edits AMCL poses, obstacle scans or motion commands.
"""
import math
import numpy as np

POLICY = 'directional_translation_evidence_v1'
PROBE_DISTANCE = .30
MIN_FIT_LOSS = .04
# Temporarily diagnostic-only: shared policy for correction and reseed reviews.
ENFORCE_DIRECTIONAL_GATE = False


def translation_profile(world, distance, grid):
    points = np.asarray(world, dtype=float).reshape(-1, 2)
    if len(points) < 60 or not np.isfinite(points).all():
        return dict(policy=POLICY, valid=False, reason='固定结构点不足', directions=[])
    # Deterministic, bounded workload even if a future source is denser.
    points = points[::max(1, int(math.ceil(len(points)/720)))]
    angles = np.arange(8)*math.pi/8
    axes = np.column_stack((np.cos(angles), np.sin(angles)))
    offsets = np.concatenate((np.zeros((1, 2)), axes*PROBE_DISTANCE, -axes*PROBE_DISTANCE))
    cells = np.floor((points[None, :, :]+offsets[:, None, :]-grid['origin'])/grid['resolution']).astype(int)
    valid = ((cells[:, :, 0] >= 0) & (cells[:, :, 0] < grid['w'])
             & (cells[:, :, 1] >= 0) & (cells[:, :, 1] < grid['h']))
    d = np.full(valid.shape, 10.)
    d[valid] = distance[cells[:, :, 1][valid], cells[:, :, 0][valid]]
    fit = np.exp(-.5*(d/.15)**2).mean(axis=1)
    directions = [dict(axis=axis.tolist(), fit_loss=float(fit[0]-max(fit[1+i], fit[9+i])))
                  for i, axis in enumerate(axes)]
    return dict(policy=POLICY, valid=True, points=len(points), baseline_fit=float(fit[0]),
                probe_m=PROBE_DISTANCE, minimum_fit_loss=MIN_FIT_LOSS,
                directions=directions, weakest_fit_loss=min(v['fit_loss'] for v in directions))


def correction_constraint(local, delta):
    """A large translation needs fresh discrimination along its own direction."""
    alignment = (local.get('resume') or {}).get('alignment') or {}
    profile = alignment.get('translation_constraint') or {}
    out = dict(ready=False, policy=POLICY, reason='等待新的位置方向约束评分')
    if not alignment.get('score_fresh') or not alignment.get('sensor_ready') or not profile.get('valid'):
        return out
    vector = np.asarray(delta['map_pose'][:2])-delta['predicted_map_pose'][:2]
    length = float(np.linalg.norm(vector))
    if not math.isfinite(length) or length <= 0:
        return out
    direction = vector/length
    candidates = profile.get('directions') or []
    if len(candidates) != 8:
        return out
    try:
        dots = [abs(float(np.dot(v['axis'], direction))) for v in candidates]
        nearest = candidates[int(np.argmax(dots))]
        loss = float(nearest['fit_loss'])
    except (KeyError, TypeError, ValueError):
        return out
    if not math.isfinite(loss) or max(dots) < .97:
        return out
    ready = loss >= MIN_FIT_LOSS
    return dict(out, ready=ready, fit_loss=loss, minimum_fit_loss=MIN_FIT_LOSS,
                correction_direction=direction.tolist(), tested_axis=nearest['axis'],
                reason='修正方向的位置可区分' if ready else
                '修正方向的位置约束不足：相邻位置同样匹配，不能确认这次平移修正')
