"""Archive and initial-pose validation for continuation mapping."""
import math,uuid
from .storage import ApiError


def resume_info(store, map_id):
    with store.lock:
        meta = store.get(map_id)
        directory = store.path(map_id)
        if meta.get('source_kind')=='manual_edit':
            return dict(map_id=map_id,map_name=meta['name'],available=False,archive_present=False,state='manual_edit',files={},source_map_id=meta.get('source_map_id'),message='人工清理版可用于导航。需要继续扫图时，请选择原始扫描图；续扫会从原始轨迹重新生成地图。')
        files = {}
        for name in ('slam_graph.data', 'slam_graph.posegraph'):
            path = directory / name
            files[name] = path.is_file() and path.stat().st_size > 0
        return dict(
            map_id=map_id, map_name=meta['name'], available=all(files.values()),
            state='available' if all(files.values()) else 'missing_archive', archive_present=all(files.values()),
            files=files, requires_localization=True,
            save_policy='new_version', preserve_source=True,
            waypoints_require_revalidation=True,
            workflow=['load_parent_map', 'rough_pose_amcl_correction', 'verify_alignment', 'restore_graph',
                      'continue_mapping', 'save_new_version'],
            message='先粗略指定机器狗的位置与朝向，AMCL 使用实时雷达自动修正；定位通过后，确认雷达与旧墙线重合再续扫。',
        )


def validate_resume(store, body):
    info = resume_info(store, body.get('map_id'))
    if info.get('state')=='manual_edit':raise ApiError(409,'manual_map_cannot_resume',info['message'])
    if not info['archive_present']:
        raise ApiError(409, 'pose_graph_missing', '缺少完整 SLAM 轨迹图，只有地图图片不能继续这次建图')
    name = body.get('name')
    if not isinstance(name, str) or not name.strip() or len(name) > 80:
        raise ApiError(422, 'invalid_name', '请输入 1–80 个字符的新版本名称')
    pose = validate_initial_pose(store, info['map_id'], body.get('initial_pose'))
    return dict(parent_map_id=info['map_id'],name=name.strip(),initial_pose=pose,amcl_relocalization=True,localization_mode='manual',generation=uuid.uuid4().hex)


def validate_initial_pose(store, map_id, pose):
    """Validate a map-frame seed independently of continuation archives."""
    if pose is None:raise ApiError(422,'initial_pose_required','请先在旧地图指定机器狗的位置与朝向')
    if pose is not None:
        if not isinstance(pose, dict) or pose.get('frame') != 'map':
            raise ApiError(422, 'invalid_initial_pose', '初始位姿必须使用所选地图的 map 坐标系')
        values = [pose.get(k) for k in ('x', 'y', 'yaw')]
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
            raise ApiError(422, 'invalid_initial_pose', '初始位姿坐标与朝向必须是有限数字')
    grid=store.grid(map_id);gx=math.floor((pose['x']-grid['origin'][0])/grid['resolution']);gy=math.floor((pose['y']-grid['origin'][1])/grid['resolution'])
    if not (0<=gx<grid['w'] and 0<=gy<grid['h']) or not 0<=grid['data'][gy*grid['w']+gx]<=19:
        raise ApiError(422,'initial_pose_not_free','初始位置必须位于旧地图的白色已观测空地')
    return [float(pose[k]) for k in ('x', 'y', 'yaw')]
