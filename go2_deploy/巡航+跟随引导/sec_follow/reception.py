"""Persist a map-scoped reception draft; coordinates stay owned by the console."""
import json
import os
import threading
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler
from .destinations import NoRedirect


class Reception:
    def __init__(self, path, destinations, token):
        self.path, self.destinations, self.token = Path(path), destinations, token
        self.lock = threading.RLock()

    def load(self):
        with self.lock:
            return json.loads(self.path.read_text(encoding='utf8')) if self.path.exists() else dict(version=0, plan=None)

    def validate(self, body):
        mid = self.destinations._id(body.get('map_id'))
        meta = self.destinations.get('/api/maps/'+mid)
        if meta.get('waypoints_require_revalidation'):
            raise ValueError('地图需要重新确认航点')
        options = self.destinations.for_map(mid, meta.get('name', mid))
        index = {p['waypoint_id']: p for p in options}
        if not options or type(body.get('revision')) is not int or body['revision'] != options[0]['revision']:
            raise ValueError('地图航点版本已变化，请重新加载并保存')
        wait = body.get('waiting_id')
        if wait not in index:
            raise ValueError('请选择该地图中有效的等待点')
        stops = body.get('stops')
        if not isinstance(stops, list) or not 1 <= len(stops) <= 20:
            raise ValueError('请选择 1–20 个接待目的地')
        checked, seen = [], set()
        for p in stops:
            wid, text = p.get('waypoint_id'), p.get('introduction', '')
            if wid not in index or wid in seen:
                raise ValueError('目的地不在当前地图或重复')
            if not isinstance(text, str) or len(text) > 180:
                raise ValueError('每个目的地的介绍限 180 字')
            seen.add(wid)
            checked.append(dict(waypoint_id=wid, name=index[wid]['name'], introduction=text.strip()))
        return dict(map_id=mid, map_name=meta.get('name', mid), revision=body['revision'],
                    waiting_id=wait, waiting_name=index[wait]['name'], stops=checked)

    def save(self, body):
        plan = self.validate(body)
        with self.lock:
            current = self.load()
            if type(body.get('version')) is not int or body['version'] != current['version']:
                raise ValueError('接待配置已被其他页面修改，请重新加载')
            value = dict(version=current['version']+1, plan=plan)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temp = self.path.with_suffix('.tmp')
            temp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf8')
            os.replace(temp, self.path)
            return value

    def voice(self, body=None):
        return self.voice_request('introductions', body)

    def voice_request(self, endpoint, body=None):
        if endpoint not in ('introductions', 'status', 'say', 'settings'):
            raise ValueError('不支持的接待语音接口')
        request = Request('http://127.0.0.1:8904/api/' + endpoint,
            data=json.dumps(body).encode() if body is not None else None,
            headers={'X-SEC-Token': self.token, 'Content-Type': 'application/json'})
        try:
            with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=4) as response:
                return json.loads(response.read(100000))
        except Exception:
            raise ValueError('到点介绍服务未就绪，请确认语音服务已更新并开启自动导航播报') from None

    def set_introductions(self, enabled):
        if type(enabled) is not bool:
            raise ValueError('播报开关无效')
        if not enabled:
            return self.voice(dict(enabled=False))
        value = self.load()
        if not value['plan']:
            raise ValueError('请先保存接待配置')
        plan = self.validate(value['plan'])
        return self.voice(dict(enabled=True, plan=plan))
