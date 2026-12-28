"""Explicit occupied/unknown-to-free edits into a new raster archive."""
import copy
import hashlib
import json
import shutil
import time
import uuid
from .storage import ApiError, atomic

MAX_ERASE_CELLS = 250000
MAX_RUNS = 10000


def decode_runs(runs, size):
    if not isinstance(runs, list) or not 1 <= len(runs) <= MAX_RUNS:
        raise ApiError(422, 'invalid_erase_runs', '请选择要修改的格子，单次最多 10000 段')
    cells = []
    previous_end = 0
    for run in runs:
        if not isinstance(run, list) or len(run) != 2 or any(type(v) is not int for v in run):
            raise ApiError(422, 'invalid_erase_runs', '编辑区域格式错误')
        start, end = run
        if not 0 <= start < end <= size or start < previous_end:
            raise ApiError(422, 'invalid_erase_runs', '编辑区域越界或重复')
        if len(cells) + end-start > MAX_ERASE_CELLS:
            raise ApiError(422, 'erase_limit', '单次最多修改 250000 格，请分多次保存')
        cells.extend(range(start, end))
        previous_end = end
    return cells


def pgm_bytes(grid):
    w, h = grid['w'], grid['h']
    data = grid['data']
    pixels = bytes(0 if data[y*w+x] >= 65 else 254 if 0 <= data[y*w+x] <= 19 else 205
                   for y in range(h-1, -1, -1) for x in range(w))
    return ('P5\n# SEC manually cleaned occupancy grid\n%d %d\n255\n'%(w, h)).encode() + pixels


def save_edited_map(store, map_id, body):
    name = body.get('name')
    if not isinstance(name, str) or not name.strip() or len(name) > 80:
        raise ApiError(422, 'invalid_name', '请输入 1–80 个字符的地图名称')
    with store.lock:
        source = store.path(map_id)
        original = store.get(map_id)
        sha = hashlib.sha256((source/'occupancy_grid.json').read_bytes()).hexdigest()
        if body.get('base_grid_sha256') != sha:
            raise ApiError(409, 'grid_conflict', '源地图已变化，请重新加载后编辑')
        waypoints = store.waypoints(map_id)
        if type(body.get('waypoints_revision')) is not int or body['waypoints_revision'] != waypoints['revision']:
            raise ApiError(409, 'revision_conflict', '源地图航点已更新，请重新加载后编辑')
        grid = copy.deepcopy(store.grid(map_id))
        erase_runs = body.get('erase_runs', [])
        fill_runs = body.get('fill_free_runs', [])
        erased = decode_runs(erase_runs, len(grid['data'])) if erase_runs != [] else []
        filled = decode_runs(fill_runs, len(grid['data'])) if fill_runs != [] else []
        if not erased and not filled:raise ApiError(422, 'empty_edit', '请先删除障碍或补充空地')
        if len(erased)+len(filled)>MAX_ERASE_CELLS or len(erase_runs)+len(fill_runs)>MAX_RUNS:
            raise ApiError(422, 'edit_limit', '单次最多修改 250000 格、10000 段，请分多次保存')
        if set(erased).intersection(filled):raise ApiError(422, 'overlapping_edit', '删除障碍与补空地区域不能重叠')
        if any(grid['data'][i] < 65 for i in erased):
            raise ApiError(422, 'not_occupied', '删除模式只处理黑色障碍；灰色未知格请使用补为空地')
        if any(not (grid['data'][i]<0 or 19<grid['data'][i]<65) for i in filled):
            raise ApiError(422, 'not_unknown', '补为空地只处理灰色未知格，不能覆盖黑色障碍或重复修改已有空地')
        previous_values = [grid['data'][i] for i in erased]
        filled_values = [grid['data'][i] for i in filled]
        for i in erased+filled:
            grid['data'][i] = 0
        # Old dynamic masks are not independent of this human edit. The source
        # archive retains them; the edited map contains its final explicit data.
        grid.pop('dynamic_cleanup', None)
        new_id = 'e_'+time.strftime('%Y%m%d_%H%M%S', time.gmtime())+'_'+uuid.uuid4().hex[:8]
        imports = store.root/'imports'; imports.mkdir(exist_ok=True)
        stage = imports/('manual_edit_'+uuid.uuid4().hex); stage.mkdir()
        target = store.maps/new_id
        try:
            (stage/'occupancy_grid.json').write_text(json.dumps(grid, separators=(',', ':')), encoding='utf-8')
            (stage/'map.pgm').write_bytes(pgm_bytes(grid))
            ox, oy = grid['origin']
            (stage/'map.yaml').write_text('image: map.pgm\nmode: trinary\nresolution: '+repr(grid['resolution'])+
                                          '\norigin: ['+repr(ox)+', '+repr(oy)+', 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n', encoding='utf-8')
            doc = copy.deepcopy(waypoints); doc['revision'] = 0
            atomic(stage/'waypoints.json', doc)
            now = time.time()
            atomic(stage/'edit_report.json', dict(source_map_id=map_id, source_grid_sha256=sha,
                    source_waypoints_revision=waypoints['revision'], edited_at=now,
                    operation='occupied_and_unknown_to_free' if erased and filled else 'unknown_to_free' if filled else 'occupied_to_free',
                    erased_cells=erased,original_values=previous_values,filled_free_cells=filled,filled_original_values=filled_values,
                    coordinate_frame_unchanged=True, source_preserved=True,
                    mapping_resume_available=False))
            values = grid['data']
            report = dict(session=original.get('source_session'), saved_at=now, state='stopped',
                          width=grid['w'], height=grid['h'], resolution_m=grid['resolution'],
                          extent_m=[grid['w']*grid['resolution'], grid['h']*grid['resolution']],
                          occupied_cells=sum(v >= 65 for v in values),
                          free_cells=sum(0 <= v <= 19 for v in values), unknown_cells=sum(v < 0 for v in values),
                          navigation_acceptance=False, source_map_id=map_id,
                          manual_edit=dict(erased_cells=len(erased),filled_free_cells=len(filled),source_preserved=True),
                          pose_graph=dict(saved=False, reason='manual_raster_edit_requires_source_graph_for_mapping'))
            report['files'] = {p.name:dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                               for p in stage.iterdir() if p.is_file()}
            atomic(stage/'save_report.json', report)
            meta = dict(id=new_id, name=name.strip(), created_at=now, width=grid['w'], height=grid['h'],
                        resolution=grid['resolution'], origin=grid['origin'], source_session=original.get('source_session'),
                        grid_sha256=hashlib.sha256((stage/'occupancy_grid.json').read_bytes()).hexdigest(),
                        waypoint_count=len(doc['waypoints']), navigation_ready=False,
                        source_kind='manual_edit', source_map_id=map_id, erased_cells=len(erased),filled_free_cells=len(filled),
                        mapping_resume_available=False)
            atomic(stage/'manifest.json', meta)
            # Publish the complete archive atomically. Never copy the source
            # pose graph: its scans would regenerate the erased raster cells.
            stage.rename(target)
            return meta
        except Exception:
            if stage.exists() and stage.resolve().parent == imports.resolve():
                shutil.rmtree(stage)
            raise
