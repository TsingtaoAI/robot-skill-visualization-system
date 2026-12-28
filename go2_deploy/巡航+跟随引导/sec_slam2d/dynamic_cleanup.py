"""Conservative raster cleanup from positive, repeated free-space observations.

This is NOT a person classifier. SLAM receives the original scan; the live and
saved navigation raster can clear small isolated remnants after valid rays pass
through them. No-return, time alone and unknown space never clear an obstacle.
Original cell values travel with the grid, including through continuation.
"""
import math
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label

POLICY = 'verified_free_islands_v1'
EPOCH_S = .75  # longer than the largest .65 s mapping accumulation window
MIN_VOTES = 5
MIN_SPAN_S = 3.
END_MARGIN_M = .30
HIT_GUARD_M = .20


def restore_raw(grid):
    result = {k: v for k, v in grid.items() if k != 'dynamic_cleanup'}
    result['data'] = list(grid['data'])
    meta = grid.get('dynamic_cleanup') or {}
    for i, value in zip(meta.get('cleared_cells', []), meta.get('raw_values', [])):
        if 0 <= int(i) < len(result['data']):
            result['data'][int(i)] = int(value)
    return result


class DynamicCleanup:
    def __init__(self, parent=None):
        self.history = {}
        self.cleared = set()
        self.anchor = None
        self.last_stamp = None
        self.resolution = None
        self.resets = 0
        self.grid_cache = None
        self.stats = dict(policy=POLICY, state='waiting_for_scan', cleared_cells=0)
        if parent:
            self.resolution = float(parent['resolution'])
            for i in (parent.get('dynamic_cleanup') or {}).get('cleared_cells', []):
                if 0 <= int(i) < parent['w'] * parent['h']:
                    x = parent['origin'][0] + (int(i) % parent['w'] + .5) * self.resolution
                    y = parent['origin'][1] + (int(i) // parent['w'] + .5) * self.resolution
                    self.cleared.add(self.key(x, y))

    def key(self, x, y):
        return (int(round(x / self.resolution)), int(round(y / self.resolution)))

    def reset(self, tf):
        self.history.clear()
        self.cleared.clear()
        self.anchor = tuple(tf)
        self.last_stamp = None
        self.resets += 1

    def apply(self, raw, scan, transform, fresh=True):
        """Return (grid, status). All poses/rays are in a single map/odom epoch."""
        r = float(raw['resolution'])
        grid = np.asarray(raw['data'], dtype=np.int16).reshape(raw['h'], raw['w'])
        occupied = grid >= 65
        if self.resolution is not None and abs(r - self.resolution) > 1e-6:
            self.reset(transform or (0., 0., 0.))
        self.resolution = r
        if transform is not None:
            if self.anchor is None:
                self.anchor = tuple(transform)
            else:
                a = self.anchor
                dyaw = math.atan2(math.sin(transform[2]-a[2]), math.cos(transform[2]-a[2]))
                # Do not project old clearing evidence across a loop-closure shift.
                if math.hypot(transform[0]-a[0], transform[1]-a[1]) > .08 or abs(dyaw) > .035:
                    self.reset(transform)

        # Connect nearby wall pixels before classifying an island. Fragmented
        # long walls, boundaries and objects connected to a wall stay protected.
        signature = (raw['w'], raw['h'], r, tuple(raw['origin']))
        cached = self.grid_cache
        if cached is None or cached[0] != signature or not np.array_equal(cached[1], grid):
            groups, count = label(binary_dilation(occupied, iterations=max(1, int(math.ceil(.10/r)))), np.ones((3, 3)))
            candidates = []
            protected = occupied.copy()
            ys, xs = np.nonzero(occupied)
            ids = groups[ys, xs]
            order = np.argsort(ids)
            for indexes in np.split(order, np.flatnonzero(np.diff(ids[order])) + 1):
                if not len(indexes):
                    continue
                cy, cx = ys[indexes], xs[indexes]
                if (cx.max()-cx.min()+1)*r > .80 or (cy.max()-cy.min()+1)*r > .80 or len(cx)*r*r > .20:
                    continue
                if cx.min() < 2 or cy.min() < 2 or cx.max() >= raw['w']-2 or cy.max() >= raw['h']-2:
                    continue
                xy = np.column_stack((cx+.5, cy+.5))*r + np.asarray(raw['origin'])
                keys = [self.key(x, y) for x, y in xy]
                candidates.append((cy, cx, xy, keys))
                protected[cy, cx] = False
            self.grid_cache = [signature, grid.copy(), candidates, protected, None, None]
        else:
            candidates, protected = cached[2], cached[3]

        status = 'waiting_for_fresh_alignment'
        score = None
        epoch = False
        world = None
        stamp = None if not scan else float(scan['stamp'])
        if fresh and transform is not None and scan and stamp is not None:
            if self.last_stamp is not None and stamp < self.last_stamp:
                self.reset(transform)
            p = scan['odom_pose']; c, s = math.cos(transform[2]), math.sin(transform[2])
            origin = np.asarray([transform[0]+c*p[0]-s*p[1], transform[1]+s*p[0]+c*p[1]])
            yaw = transform[2]+p[2]; c, s = math.cos(yaw), math.sin(yaw)
            rays = np.asarray(scan['xy'], dtype=float).reshape(-1, 2)
            rays = rays[np.isfinite(rays).all(axis=1)]
            ranges = np.linalg.norm(rays, axis=1)
            good = (ranges > .05) & (ranges <= 10.)
            rays, ranges = rays[good], ranges[good]
            world = rays @ np.array([[c, s], [-s, c]]) + origin
            cells = np.floor((world - raw['origin'])/r).astype(int)
            valid = (cells[:, 0] >= 0) & (cells[:, 0] < raw['w']) & (cells[:, 1] >= 0) & (cells[:, 1] < raw['h'])
            inside = cells[valid]
            known = grid[inside[:, 1], inside[:, 0]] >= 0
            inside = inside[known]
            if len(inside) >= 40 and np.any(protected):
                if self.grid_cache[4] is None:
                    self.grid_cache[4] = distance_transform_edt(~occupied)*r
                    self.grid_cache[5] = distance_transform_edt(~protected)*r
                distance, structural = self.grid_cache[4:6]
                score = float(np.mean(distance[inside[:, 1], inside[:, 0]] <= .10))
                support = int(np.sum(structural[inside[:, 1], inside[:, 0]] <= .10))
                if score >= .80 and support >= 30:
                    status = 'observing'
                    epoch = self.last_stamp is None or stamp-self.last_stamp >= EPOCH_S
                else:
                    status = 'alignment_not_strong_enough'
            else:
                status = 'insufficient_structural_returns'

        cleaned = []
        pending = 0
        for cy, cx, xy, keys in candidates:
            hit = False
            # Hits always veto cleanup, even when map/scan agreement is poor.
            if world is not None and len(world):
                hit = bool(np.any(np.sum((xy[:, None, :]-world[None, :, :])**2, axis=2) <= HIT_GUARD_M**2))
            if hit:
                for k in keys:
                    self.history.pop(k, None)
                    self.cleared.discard(k)
            elif epoch and len(world):
                v = xy-origin
                direction = (world-origin)/ranges[:, None]
                along = v @ direction.T
                perp2 = np.maximum(0., np.sum(v*v, axis=1)[:, None]-along*along)
                # An actual ray must cross the cell's inner disk and continue
                # at least 30 cm beyond it. Never interpolate missing beams.
                through = np.any((perp2 <= (.45*r)**2) & (along >= .25) & (ranges[None, :]-along >= END_MARGIN_M), axis=1)
                for k, observed_free in zip(keys, through):
                    if not observed_free:
                        continue
                    h = self.history.get(k)
                    if h is None or stamp-h[2] > 8.:
                        h = [0, stamp, stamp]
                    h[0] += 1; h[2] = stamp
                    self.history[k] = h
                verified = all(k in self.cleared or (k in self.history and self.history[k][0] >= MIN_VOTES and self.history[k][2]-self.history[k][1] >= MIN_SPAN_S) for k in keys)
                if verified:
                    self.cleared.update(keys)
            if all(k in self.cleared for k in keys):
                cleaned.extend((cy*raw['w']+cx).tolist())
            elif any(k in self.history for k in keys):
                pending += 1

        if epoch:
            self.last_stamp = stamp
        # Keep memory bounded to cells still belonging to eligible islands.
        current_keys = {k for _, _, _, keys in candidates for k in keys}
        self.history = {k: v for k, v in self.history.items() if k in current_keys}
        # Confirmed masks persist while a mapper temporarily removes a remnant;
        # graph corrections reset them; any fresh hit restores the raw obstacle.
        if len(self.cleared) > 20000:
            self.cleared.intersection_update(current_keys)
        cleaned = sorted(cleaned)
        values = [int(raw['data'][i]) for i in cleaned]
        data = list(raw['data'])
        for i in cleaned:
            data[i] = 0
        self.stats = dict(policy=POLICY, state=status, cleared_cells=len(cleaned),
                          cleared_area_m2=round(len(cleaned)*r*r, 4), candidate_islands=len(candidates),
                          pending_islands=pending, alignment_ratio=score, evidence_resets=self.resets,
                          required_observations=MIN_VOTES, minimum_span_s=MIN_SPAN_S)
        result = dict(raw, data=data, dynamic_cleanup=dict(self.stats, cleared_cells=cleaned, raw_values=values))
        return result, dict(self.stats)
