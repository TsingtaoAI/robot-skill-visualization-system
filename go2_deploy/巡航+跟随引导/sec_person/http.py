"""Authenticated optional HTTP boundary. Navigation has no dependency on it."""
import json
import secrets
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from .enrollment import VIEWS


def make_handler(service, token):
    web = Path(__file__).parent / 'web'

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def setup(self):
            super().setup()
            self.connection.settimeout(8)

        def reply(self, code, value, kind='application/json'):
            raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode() if kind == 'application/json' else value
            self.send_response(code)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.end_headers(); self.wfile.write(raw)

        def handle_request(self, write=False):
            try:
                url = urlparse(self.path)
                query = parse_qs(url.query)
                supplied = self.headers.get('X-SEC-Token', '')
                if not write:
                    supplied = supplied or query.get('token', [''])[0]
                if not secrets.compare_digest(supplied, token):
                    return self.reply(401, dict(error='请从已登录的工作台打开人物识别'))
                if write:
                    origin = self.headers.get('Origin')
                    if origin and urlparse(origin).netloc != self.headers.get('Host'):
                        return self.reply(403, dict(error='拒绝跨站操作'))
                    size = int(self.headers.get('Content-Length', '0'))
                    limit = 32768 if url.path == '/api/reception' else 4096
                    if not 2 <= size <= limit:
                        return self.reply(400, dict(error='请求大小无效'))
                    body = json.loads(self.rfile.read(size))
                    if not isinstance(body, dict):
                        raise ValueError('请求必须是对象')
                    guidance = getattr(service, 'guidance', None)
                    task = getattr(service, 'reception_task', None)
                    if task is not None:
                        if url.path == '/api/reception-task/start':
                            return self.reply(202, task.start(body))
                        if url.path == '/api/reception-task/stop':
                            return self.reply(200, task.stop())
                        if url.path == '/api/reception-task/heartbeat':
                            return self.reply(200, task.touch(body))
                        if task.status()['active'] and url.path in ('/api/guidance/start', '/api/escort/start', '/api/follow-preview', '/api/start'):
                            raise ValueError('完整接待任务正在运行，请使用停止接待后再进行单步调试')
                        if url.path in ('/api/stop', '/api/clear', '/api/enroll', '/api/source', '/api/escort/stop', '/api/guidance/stop', '/api/identity', '/api/reception'):
                            if task.status()['active']: task.stop('人工操作已取消完整接待任务')
                    if guidance is not None:
                        if url.path == '/api/guidance/start':
                            return self.reply(202, guidance.start(body))
                        if url.path == '/api/guidance/stop':
                            return self.reply(200, guidance.stop())
                        if url.path == '/api/guidance/heartbeat':
                            return self.reply(200, guidance.touch(body))
                        if url.path in ('/api/stop', '/api/clear', '/api/enroll', '/api/source', '/api/escort/stop') or (url.path == '/api/identity' and body.get('enabled') is not True):
                            guidance.stop()
                    if url.path == '/api/qwen/config':
                        return self.reply(200, service.qwen.configure(body))
                    if url.path == '/api/qwen/test':
                        return self.reply(202, service.qwen.start('test'))
                    if url.path == '/api/qwen/review':
                        return self.reply(202, service.qwen_review(body))
                    if url.path == '/api/reception':
                        return self.reply(200, service.reception.save(body))
                    if url.path == '/api/reception/introductions':
                        return self.reply(200, service.reception.set_introductions(body.get('enabled')))
                    if url.path == '/api/start':
                        service.touch(); return self.reply(200, service.start())
                    if url.path == '/api/stop':
                        return self.reply(200, service.stop())
                    if url.path == '/api/enroll':
                        return self.reply(200, dict(target=service.enroll(body)))
                    if url.path == '/api/clear':
                        service.clear(); return self.reply(200, dict(target=None))
                    if url.path == '/api/identity':
                        return self.reply(200, service.set_identity(body.get('enabled')))
                    if url.path == '/api/follow-preview':
                        return self.reply(404, dict(error='请使用主工作台的人物跟随页面'))
                    if url.path == '/api/source':
                        return self.reply(200, service.set_source(body.get('source')))
                    if url.path == '/api/escort/start':
                        service.touch(); return self.reply(200, service.escort_start(body))
                    if url.path == '/api/escort/handoff':
                        service.touch(); return self.reply(200, service.escort_handoff())
                    if url.path == '/api/escort/stop':
                        return self.reply(200, service.escort_stop())
                else:
                    if url.path == '/api/qwen/status':
                        return self.reply(200, service.qwen_status())
                    if url.path == '/api/reception':
                        return self.reply(200, service.reception.load())
                    if url.path == '/api/reception/introductions':
                        return self.reply(200, service.reception.voice())
                    if url.path == '/api/reception/grid':
                        mid = service.destinations._id(query.get('map_id', [''])[0])
                        return self.reply(200, service.destinations.grid(mid))
                    if url.path == '/api/status':
                        service.touch()
                        result = service.status()
                        guidance = getattr(service, 'guidance', None)
                        if guidance is not None: result['guidance'] = guidance.status()
                        task = getattr(service, 'reception_task', None)
                        if task is not None: result['reception_task'] = task.status()
                        return self.reply(200, result)
                    if url.path == '/api/escort/destinations':
                        if service.destinations is None:
                            raise ValueError('目的地读取尚未配置')
                        return self.reply(200, service.destinations.list())
                    if url.path == '/api/frame':
                        f = service.frame(query.get('id', [''])[0])
                        return self.reply(200, f['_jpeg'], 'image/jpeg')
                    if url.path.startswith('/api/sample/'):
                        view = url.path.removeprefix('/api/sample/')
                        if view not in VIEWS:
                            return self.reply(404, dict(error='样本不存在'))
                        with service.lock:
                            raw = service.enrollment.sample(view)
                            if raw is None:
                                return self.reply(404, dict(error='尚未登记该视角'))
                            return self.reply(200, raw, 'image/jpeg')
                    static = {'/': ('panel.html', 'text/html; charset=utf-8'),
                              '/panel.js': ('panel.js', 'text/javascript; charset=utf-8'),
                              '/reception.js': ('reception.js', 'text/javascript; charset=utf-8'),
                              '/workflow.js': ('workflow.js', 'text/javascript; charset=utf-8'),
                              '/guidance.js': ('guidance.js', 'text/javascript; charset=utf-8'),
                              '/reception-task.js': ('reception-task.js', 'text/javascript; charset=utf-8'),
                              '/panel.css': ('panel.css', 'text/css; charset=utf-8')}
                    if url.path in static:
                        name, kind = static[url.path]
                        raw = (web / name).read_bytes().replace(b'__TOKEN__', token.encode())
                        return self.reply(200, raw, kind)
                return self.reply(404, dict(error='接口不存在'))
            except (ValueError, KeyError, TypeError) as exc:
                self.reply(400, dict(error=str(exc)))
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return
            except Exception:
                self.reply(503, dict(error='人物识别服务异常，请停止后重试'))

        def do_GET(self):
            self.handle_request()

        def do_POST(self):
            self.handle_request(True)

    return Handler
