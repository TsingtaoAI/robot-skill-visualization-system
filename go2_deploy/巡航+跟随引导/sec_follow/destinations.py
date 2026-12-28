"""Read existing map waypoints over the authenticated console HTTP contract.

Does not import navigation, write maps, plan paths or start tasks.
"""
import json
import math
import re
import time
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        raise ValueError('工作台读取地址发生重定向，已拒绝转发认证信息')


class Destinations:
    def __init__(self, token, get_json=None):
        self.token = token
        self.get = get_json or self._get

    def _get(self, path, limit=1_000_000):
        request = Request('http://127.0.0.1:8902'+path, headers={'X-SEC-Token': self.token})
        try:
            with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=2) as response:
                raw = response.read(limit + 1)
                if len(raw) > limit:
                    raise ValueError('工作台航点数据过大')
                return json.loads(raw)
        except (OSError, ValueError) as exc:
            raise ValueError('无法读取地图工作台，请先启动原工作台再重试') from exc

    @staticmethod
    def _id(value):
        if not isinstance(value, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,100}', value):
            raise ValueError('地图或航点编号无效')
        return value

    def grid(self, mid):
        # Occupancy grids are larger than waypoint documents; keep separate bounds.
        return self._get('/api/maps/'+self._id(mid)+'/grid', limit=4_000_000)

    def for_map(self, mid, name):
        doc = self.get('/api/maps/'+self._id(mid)+'/waypoints')
        if type(doc.get('revision')) is not int or doc['revision'] < 0:
            raise ValueError('航点版本无效')
        points = doc.get('waypoints')
        if not isinstance(points, list) or len(points) > 1000:
            raise ValueError('航点列表无效')
        result = []
        for p in points:
            if any(type(p.get(k)) not in (int, float) or not math.isfinite(p[k]) for k in ('x','y','yaw')):
                raise ValueError('航点坐标无效')
            result.append(dict(map_id=mid, map_name=str(name)[:80], revision=doc['revision'],
                               waypoint_id=self._id(p.get('id')), name=str(p.get('name','航点'))[:80],
                               x=p['x'], y=p['y'], yaw=p['yaw']))
        return result

    def list(self):
        maps = self.get('/api/maps').get('maps')
        if not isinstance(maps, list) or len(maps) > 100:
            raise ValueError('地图列表无效或过大')
        result, started = [], time.monotonic()
        for m in maps:
            if time.monotonic()-started > 3:
                raise ValueError('读取航点超时，请稍后重试')
            # Freshly resurveyed maps need the existing revalidation workflow.
            if m.get('waypoints_require_revalidation') or not m.get('waypoint_count'):
                continue
            result.extend(self.for_map(m['id'], m.get('name', m['id'])))
        return dict(destinations=result)

    def resolve(self, selection):
        if not isinstance(selection, dict):
            raise ValueError('请选择原工作台中已保存的航点')
        mid = self._id(selection.get('map_id'))
        meta = self.get('/api/maps/'+mid)
        if meta.get('waypoints_require_revalidation'):
            raise ValueError('地图航点需要在原工作台重新确认')
        options = self.for_map(mid, meta.get('name', mid))
        for point in options:
            if point['waypoint_id'] == selection.get('waypoint_id'):
                if type(selection.get('revision')) is not int or selection['revision'] != point['revision']:
                    raise ValueError('航点已修改，请重新加载目的地')
                return point  # Coordinates come from the console, never the browser.
        raise ValueError('目的地已删除，请重新加载航点')
