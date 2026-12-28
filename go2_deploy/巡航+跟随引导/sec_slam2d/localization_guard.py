"""One tracking quality gate; custom map-fit scores are diagnostic after startup."""
import math

TRACKING_POLICY = 'nav2_owner_diagnostics_20261028'
# Recovery already requires distinct stable observations in LocalizationPause /
# CorrectionReview; do not add stricter covariance thresholds after stopping.
TRACKING_XY_LIMIT_M = .25
TRACKING_YAW_LIMIT_DEG = 15.


def finite(v):
    return type(v) in (int, float) and math.isfinite(v) and v >= 0


def quality_summary(local):
    d = local.get('localization') or {}
    a = (local.get('resume') or {}).get('alignment') or {}
    p = d.get('particles') or {}
    return dict(pose_stamp=d.get('pose_stamp'), std_xy_m=d.get('std_xy_m'),
                std_yaw_deg=d.get('std_yaw_deg'), particle_fraction=p.get('fraction'),
                wall_ratio=a.get('ratio'), wall_median_m=a.get('median_m'),
                raw_wall_ratio=a.get('raw_ratio',a.get('ratio')),
                occluded_fraction=a.get('occluded_fraction',0.),
                eligible_points=a.get('eligible_points',a.get('points')),
                support_sectors=a.get('support_sectors'))


def refinement_status(local, recovering=False):
    a = (local.get('resume') or {}).get('alignment') or {}
    d = local.get('localization') or {}
    p = d.get('particles') or {}
    xy, yaw = d.get('std_xy_m'), d.get('std_yaw_deg')
    fraction, xy90, yaw90 = p.get('fraction'), p.get('xy90_m'), p.get('yaw90_deg')
    valid = all(finite(v) for v in (xy, yaw, fraction, xy90, yaw90)) and fraction <= 1. and p.get('count', 0) >= 50
    strong = bool(a.get('scan_ready') and a.get('eligible_points', a.get('points', 0)) >= 90 and
                  finite(a.get('ratio')) and a['ratio'] >= .85 and
                  finite(a.get('median_m')) and a['median_m'] <= .10)
    supported_recovery = bool(valid and strong and fraction >= .90 and xy90 <= .45 and yaw90 <= 15.)
    xy_limit = TRACKING_XY_LIMIT_M
    yaw_limit = TRACKING_YAW_LIMIT_DEG
    reason = None
    failure_kind = None
    if not d.get('fresh') or not d.get('initialized'):
        failure_kind = 'data'
        reason = d.get('message') or '等待新鲜的定位数据'
    elif not valid:
        failure_kind = 'amcl'
        reason = '定位不确定性或候选位置数据无效'
    elif not a.get('sensor_ready'):
        failure_kind = 'data'
        reason = '雷达或地图变换数据未就绪，保持原地复核'
    elif fraction < .90:
        failure_kind = 'amcl'
        reason = '集中候选 %.1f%%，尚未达到 90%%'%(fraction*100)
    elif xy > xy_limit or yaw > yaw_limit:
        failure_kind = 'amcl'
        reason = '位置不确定性 %.1f cm / 朝向 %.1f°，%s要求 ≤%.0f cm / %.0f°'%(xy*100, yaw, '恢复' if recovering else '途中跟踪', xy_limit*100, yaw_limit)
    soft = bool(reason and valid and d.get('fresh') and d.get('initialized') and strong and
                xy <= .30 and yaw <= 12. and fraction >= .85 and xy90 <= .50 and yaw90 <= 20.)
    return dict(ready=reason is None, reason=reason, failure_kind=failure_kind, policy=TRACKING_POLICY,
                xy_limit_m=xy_limit, yaw_limit_deg=yaw_limit, recovering=recovering,
                mode='hold' if reason else 'normal', soft_eligible=soft,
                strong_wall_match=strong, supported_recovery=supported_recovery,
                measurements=quality_summary(local),
                geometry_diagnostic=dict(ready=a.get('scan_ready'), reason=a.get('reason'), enforced=False),
                message=reason or 'AMCL 与传感器跟踪正常；墙线评分仅作诊断')


def tracking_status(local, recovering=False):
    """After startup, do not turn covariance/particle scores into motor permits.

    Initial acquisition and optional ICP refinement retain their strict gates.
    Missing/stale pose, invalid transforms and lidar loss remain real failures.
    """
    d = local.get('localization') or {}
    a = (local.get('resume') or {}).get('alignment') or {}
    reason = None
    if not d.get('fresh') or not d.get('initialized'):
        reason = '定位数据未就绪或已过期'
    elif any(not isinstance(local.get(k), (list, tuple)) or len(local[k]) != 3
             or not all(type(v) in (int, float) and math.isfinite(v) for v in local[k])
             for k in ('map_pose', 'pose')):
        reason = '定位坐标或里程计坐标无效'
    elif not a.get('sensor_ready'):
        reason = '雷达或地图变换数据未就绪'
    return dict(ready=reason is None, reason=reason,
                failure_kind='data' if reason else None, policy=TRACKING_POLICY,
                mode='hold' if reason else 'normal', recovering=recovering,
                soft_eligible=False, measurements=quality_summary(local),
                uncertainty_diagnostic=dict(enforced=False),
                geometry_diagnostic=dict(ready=a.get('scan_ready'), reason=a.get('reason'), enforced=False),
                message=reason or '导航由 Nav2 控制；不确定性与墙线评分仅作诊断')


class TerminalEvidenceMonitor:
    """Use the shared tracking gate at heading and arrival, without score timers.

    The owner still verifies actual standstill, final tolerances, cancellation,
    odometry motion and localization jumps. Initial localization is unchanged.
    """
    def reset(self):
        pass

    def evaluate(self, local, now):
        return dict(tracking_status(local), evidence_source='shared_tracking_quality')


def localization_reason(local, recovering=False):
    return tracking_status(local, recovering)['reason']


class TrackingMonitor:
    """Tracking owns data validity only; AMCL statistics are diagnostic."""
    def __init__(self):
        self.reset()

    def reset(self):
        pass

    def evaluate(self, local, now, recovering=False, waiting=False):
        return tracking_status(local, recovering)


def limit_tracking_velocity(velocity, tracking):
    if tracking.get('mode') != 'caution':
        return list(velocity)
    vx, vy, w = velocity
    scale = min(1., tracking.get('linear_limit_mps', .15)/max(math.hypot(vx, vy), 1e-9),
                tracking.get('angular_limit_rps', .35)/max(abs(w), 1e-9))
    # Scale the whole twist to preserve turning radius and both yaw directions.
    return [vx*scale, vy*scale, w*scale]


class LocalizationPause:
    """Hold zero; timeout=None keeps the task until distinct stable samples."""
    def __init__(self, timeout=8., stable_seconds=1.):
        self.timeout = timeout
        self.stable_seconds = stable_seconds
        self.reset()

    def reset(self):
        self.started = None
        self.good_since = None
        self.last_stamp = None
        self.samples = 0
        self.reason = None

    def update(self, reason, stamp, now):
        if self.started is None and not reason:
            return dict(holding=False, timed_out=False, recovered=False)
        if self.started is None:
            self.started = now
        elapsed = now-self.started
        new_sample = finite(stamp) and (self.last_stamp is None or stamp > self.last_stamp)
        if reason:
            self.reason = reason
            self.good_since = None
            self.samples = 0
        elif new_sample:
            if self.good_since is None:
                self.good_since = now
            self.samples += 1
        if finite(stamp) and (self.last_stamp is None or stamp > self.last_stamp):
            self.last_stamp = stamp
        if not reason and new_sample and (self.timeout is None or elapsed <= self.timeout) and self.good_since is not None and self.samples >= 3 and now-self.good_since >= self.stable_seconds:
            result = dict(holding=False, timed_out=False, recovered=True, elapsed_s=elapsed,
                          samples=self.samples, previous_reason=self.reason)
            self.reset()
            return result
        current_reason = reason or '定位已改善，等待至少 3 帧新定位连续稳定 1 秒'
        return dict(holding=True, timed_out=self.timeout is not None and elapsed>=self.timeout, recovered=False,
                    elapsed_s=elapsed, timeout_s=self.timeout, samples=self.samples,
                    reason=current_reason, previous_reason=self.reason)
