"""Read-only task diagnostics and lease checks extracted without policy changes."""
import json, math, time

def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}

def startup_alignment_reason(local):
    """Explain unavailable current localization evidence at plan/start time."""
    align = (local.get('resume') or {}).get('alignment') or {}
    detail = local.get('localization') or {}
    if detail and (not detail.get('ready')):
        return detail.get('message') or 'AMCL 定位尚未收敛'
    if align.get('model') in ('occlusion_aware_v1', 'occlusion_weighted_v2') and (not align.get('geometry_ready')):
        return align.get('reason') or '用于定位的稳定结构不足'
    if align.get('points', 0) < 60:
        return '定位等待：有效雷达点 %d，要求至少 60 个' % align.get('points', 0)
    if align.get('ratio', 0) < 0.65:
        return '墙线匹配不足：%.0f%%，要求至少 65%%' % (100 * align.get('ratio', 0))
    median = align.get('median_m')
    if median is None:
        return '正在等待雷达与地图的距离检查结果'
    if median > 0.15:
        return '墙线距离偏差 %.1f cm，要求不超过 15 cm' % (median * 100)
    if not align.get('scan_ready'):
        return '墙线匹配已达标；正在等待新鲜的雷达扫描与地图坐标变换'
    return '等待当前雷达与 AMCL 定位结果就绪'

def lease_status(lease, run_id):
    now = time.monotonic()
    age = now - lease.get('monotonic', 0)
    ttl = min(3.0, lease.get('ttl', 3.0))
    same = bool(run_id and lease.get('run_id') == run_id)
    return dict(valid=same and math.isfinite(age) and math.isfinite(ttl) and (0 <= age < ttl), age_s=age, ttl_s=ttl, run_matches=same)
