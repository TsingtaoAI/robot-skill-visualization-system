"""One free-space interpretation for the Nav2 map and path verification.

The original map remains unchanged for AMCL, display, and editing. This map is
only published to Nav2's global static layer. Forbidden cells seed its EXISTING
inflation layer; no second dilation or footprint enlargement is applied.
"""
import numpy as np

REVISION = 'nav2_shared_free_space_20261030'


def planning_cells(data):
    values = np.asarray(data)
    return np.where((values >= 0) & (values <= 19), 0, 100).astype(np.int8).ravel().tolist()


def check_path(grid, clearance, xy, minimum_required):
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2 or not np.isfinite(xy).all():
        raise RuntimeError('规划没有生成有效路径')
    samples = np.concatenate([
        np.linspace(a, b, max(2, int(np.linalg.norm(b-a)/.025)+1))
        for a, b in zip(xy[:-1], xy[1:])])
    cells = np.floor((samples-np.asarray(grid['origin']))/grid['resolution']).astype(int)
    cols, rows = cells[:, 0], cells[:, 1]
    if np.any((cols<0)|(cols>=grid['w'])|(rows<0)|(rows>=grid['h'])):
        raise RuntimeError('规划路径越出地图，请核对该处地图覆盖范围')
    margins = clearance[rows, cols]
    index = int(np.argmin(margins))
    minimum = float(margins[index])
    if minimum < minimum_required:
        if margins[0] < minimum_required: label, index = '起点附近', 0
        elif margins[-1] < minimum_required: label, index = '目标点附近', len(samples)-1
        else: label = '沿途通道'
        raise RuntimeError('%s净空不足：地图位置 (%.2f, %.2f)，距障碍或未知区 %.1f 厘米，要求 %.1f 厘米；请核对该处地图'
                           % (label, samples[index,0], samples[index,1], margins[index]*100, minimum_required*100))
    return xy, minimum
