"""Bounded 2-D point-to-line ICP against occupied map boundaries."""
import math
import time
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.spatial import cKDTree

POLICY = 'stationary_point_to_line_v1'


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def project(xy, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return xy @ np.array([[c, s], [-s, c]]) + pose[:2]


class MapICP:
    def __init__(self, grid):
        self.grid = grid
        occupied = np.asarray(grid['data']).reshape(grid['h'], grid['w']) >= 65
        y, x = np.nonzero(occupied & ~binary_erosion(occupied))
        points = np.column_stack((x+.5, y+.5))*grid['resolution'] + np.asarray(grid['origin'])
        if len(points) > 30000:
            points = points[::int(math.ceil(len(points)/30000))]
        if len(points) < 30:
            raise ValueError('地图墙线不足，无法进行 ICP')
        tree = cKDTree(points)
        distances, ids = tree.query(points, k=9, distance_upper_bound=max(.22, grid['resolution']*4.5))
        valid = np.isfinite(distances)
        count = valid.sum(axis=1)
        neighbors = points[np.minimum(ids, len(points)-1)]
        mean = (neighbors*valid[:, :, None]).sum(axis=1)/np.maximum(count, 1)[:, None]
        centered = (neighbors-mean[:, None, :])*valid[:, :, None]
        covariance = np.einsum('nki,nkj->nij', centered, centered)/np.maximum(count, 1)[:, None, None]
        eig, vectors = np.linalg.eigh(covariance)
        good = (count >= 5) & (eig[:, 1] > 1e-5) & (eig[:, 0]/np.maximum(eig[:, 1], 1e-9) <= .20)
        self.target = points[good]
        self.normals = vectors[good, :, 0]
        if len(self.target) < 30:
            raise ValueError('地图缺少可靠直线边界，ICP 暂不可用')
        self.tree = cKDTree(self.target)

    def correspondences(self, xy, pose):
        world = project(xy, pose)
        distance, ids = self.tree.query(world, distance_upper_bound=.30)
        mask = np.isfinite(distance)
        normals = self.normals[np.minimum(ids, len(self.target)-1)]
        target = self.target[np.minimum(ids, len(self.target)-1)]
        residual = np.sum(normals*(world-target), axis=1)
        rotated = world-pose[:2]
        j = np.column_stack((normals, -normals[:, 0]*rotated[:, 1]+normals[:, 1]*rotated[:, 0]))
        return world, mask, residual, j

    def match(self, scan_xy, pose):
        started = time.monotonic()
        xy = np.asarray(scan_xy, dtype=float).reshape(-1, 2)
        xy = xy[np.isfinite(xy).all(axis=1)]
        ranges = np.linalg.norm(xy, axis=1)
        xy = xy[(ranges >= .45) & (ranges <= 10.)]
        if len(xy):
            _, indexes = np.unique(np.floor(xy/.05).astype(int), axis=0, return_index=True)
            xy = xy[np.sort(indexes)]
        if len(xy) > 650:
            xy = xy[np.linspace(0, len(xy)-1, 650).astype(int)]
        initial = np.asarray(pose, dtype=float)
        if initial.shape != (3,) or not np.isfinite(initial).all():
            raise ValueError('ICP 初始位姿无效')
        before_world, before_mask, before_residual, _ = self.correspondences(xy, initial)
        current = initial.copy(); reason = None; iterations = 0; conditioning = 0.
        if len(xy) < 80 or int(before_mask.sum()) < 60:
            reason = '有效雷达或地图对应点不足'
        else:
            for i in range(15):
                iterations = i+1
                _, mask, residual, j = self.correspondences(xy, current)
                if mask.sum() < 60:
                    reason = '可靠对应点不足'; break
                jj, rr = j[mask], residual[mask]
                weight = np.minimum(1., .05/np.maximum(np.abs(rr), 1e-9))
                weighted = jj*np.sqrt(weight)[:, None]
                translation = np.linalg.eigvalsh(weighted[:, :2].T@weighted[:, :2])
                norms = np.linalg.norm(weighted, axis=0)
                normalized = weighted/np.maximum(norms, 1e-9)
                eig = np.linalg.eigvalsh(normalized.T@normalized)
                conditioning = float(min(translation[0]/max(translation[-1], 1e-9), eig[0]/max(eig[-1], 1e-9)))
                if conditioning < .025:
                    reason = '场景约束不足：长走廊或单面墙，跳过自动修正'; break
                delta = np.linalg.lstsq(weighted, -rr*np.sqrt(weight), rcond=None)[0]
                scale = min(1., .08/max(np.linalg.norm(delta[:2]), 1e-9), math.radians(3)/max(abs(delta[2]), 1e-9))
                current += delta*scale; current[2] = wrap(current[2])
                if np.linalg.norm(current[:2]-initial[:2]) > .25 or abs(wrap(current[2]-initial[2])) > math.radians(8):
                    reason = '所需修正超过局部搜索范围'; break
                if np.linalg.norm(delta[:2]) < .0005 and abs(delta[2]) < math.radians(.03):break
                if time.monotonic()-started > .15:
                    reason = 'ICP 计算超过 150 ms，本次跳过'; break
        after_world, after_mask, after_residual, _ = self.correspondences(xy, current)
        common = before_mask & after_mask
        before_rmse = float(np.sqrt(np.mean(before_residual[common]**2))) if common.any() else None
        after_rmse = float(np.sqrt(np.mean(after_residual[common]**2))) if common.any() else None
        translation = float(np.linalg.norm(current[:2]-initial[:2])); rotation = abs(wrap(current[2]-initial[2]))
        fraction = float(after_mask.mean()) if len(xy) else 0.
        before_fraction = float(before_mask.mean()) if len(xy) else 0.
        candidate_cell = np.floor((current[:2]-self.grid['origin'])/self.grid['resolution']).astype(int)
        inside = 0 <= candidate_cell[0] < self.grid['w'] and 0 <= candidate_cell[1] < self.grid['h']
        free = inside and 0 <= self.grid['data'][int(candidate_cell[1])*self.grid['w']+int(candidate_cell[0])] <= 19
        no_change = False
        if reason is None:
            if translation > .15 or rotation > math.radians(5):reason = '修正幅度超过 15 cm / 5°，仅展示对比'
            elif not free:reason = '候选机身位置落在障碍或未知区域'
            elif fraction < .70 or fraction < before_fraction-.03 or after_rmse is None or after_rmse > .07:reason = '配准后匹配质量不足'
            elif before_rmse <= .025:
                no_change = True; reason = '当前雷达已经贴合，保留 AMCL 位置'
            elif before_rmse-after_rmse < max(.005, before_rmse*.15):reason = '匹配改善不足，保留 AMCL 位置'
        take = np.linspace(0, max(0, len(xy)-1), min(160, len(xy))).astype(int)
        return dict(policy=POLICY, accepted=reason is None, unchanged=no_change, reason=reason or '局部配准通过',
                    before_pose=initial.tolist(), candidate_pose=current.tolist(), translation_m=translation,
                    rotation_deg=math.degrees(rotation), before_rmse_m=before_rmse, after_rmse_m=after_rmse,
                    before_fraction=before_fraction, after_fraction=fraction, points=len(xy),
                    correspondences=int(after_mask.sum()), conditioning=conditioning, iterations=iterations,
                    compute_ms=(time.monotonic()-started)*1000,
                    before_xy=before_world[take].round(4).tolist(), after_xy=after_world[take].round(4).tolist())
