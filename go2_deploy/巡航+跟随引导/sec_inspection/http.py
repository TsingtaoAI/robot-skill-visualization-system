"""HTTP adapter preserving this service's existing wire contract."""

import json, re, secrets
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse


def make_handler(worker, token, origins, root):
    ROOT = root

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, body, kind="application/json; charset=utf-8"):
            raw = (
                json.dumps(body, ensure_ascii=False).encode()
                if isinstance(body, dict)
                else body
            )
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            origin = self.headers.get("Origin")
            if origin in origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header(
                    "Access-Control-Allow-Headers", "X-SEC-Token, Content-Type"
                )
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self):
            self.reply(204 if self.headers.get("Origin") in origins else 403, b"")

        def dispatch(self, write=False):
            try:
                self.connection.settimeout(6)
                u = urlparse(self.path)
                path = u.path
                supplied = self.headers.get("X-SEC-Token") or (
                    "" if write else parse_qs(u.query).get("token", [""])[0]
                )
                if not secrets.compare_digest(supplied, token):
                    self.reply(401, dict(error="访问令牌无效"))
                    return
                if (
                    write
                    and self.headers.get("Origin")
                    and self.headers["Origin"] not in origins
                ):
                    self.reply(403, dict(error="拒绝跨站操作"))
                    return
                if not write:
                    if path == "/":
                        self.reply(
                            200,
                            (ROOT / "panel.html").read_bytes(),
                            "text/html; charset=utf-8",
                        )
                        return
                    if path == "/api/status":
                        self.reply(200, worker.info())
                        return
                    if path == "/api/records":
                        query = {k: v[-1] for k, v in parse_qs(u.query).items() if k != "token"}
                        self.reply(200, worker.list_records(query))
                        return
                    m = re.fullmatch(
                        r"/photo/(obs_[0-9a-f]{20})/(view_0[0-5]\.jpg)", path
                    )
                    if m:
                        p = worker.runs / m[1] / m[2]
                        if p.exists():
                            self.reply(200, p.read_bytes(), "image/jpeg")
                            return
                else:
                    length = int(self.headers.get("Content-Length", "0"))
                    if (
                        not 0 < length < 8192
                        or self.headers.get_content_type() != "application/json"
                    ):
                        raise ValueError("请求格式无效")
                    body = json.loads(self.rfile.read(length))
                    if not isinstance(body, dict):
                        raise ValueError("请求必须是JSON对象")
                    if path == "/api/settings":
                        self.reply(200, worker.configure(body))
                        return
                    if path == "/api/vlm":
                        self.reply(200, worker.configure_vlm(body))
                        return
                    if path == "/api/photos/delete-batch":
                        self.reply(200, worker.delete_batch(body))
                        return
                    if path == "/api/records/delete":
                        self.reply(200, worker.delete_batch(body, records=True))
                        return
                    if path == "/api/photos/delete":
                        self.reply(200, worker.delete_photo_request(body))
                        return
                self.reply(404, dict(error="接口不存在"))
            except (ValueError, KeyError, TypeError) as exc:
                self.reply(400, dict(error=str(exc)))
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            except Exception as exc:
                self.reply(503, dict(error=str(exc)[:160]))

        def do_GET(self):
            self.dispatch()

        def do_POST(self):
            self.dispatch(True)

    return Handler
