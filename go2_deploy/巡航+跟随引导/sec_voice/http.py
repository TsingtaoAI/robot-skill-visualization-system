"""HTTP adapter preserving this service's existing wire contract."""

from .phrases import describe

import json, re, secrets
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse


def make_handler(voice, token, origins, root):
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
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors "
                + " ".join(origins),
            )
            origin = self.headers.get("Origin")
            if origin in origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header(
                    "Access-Control-Allow-Headers", "Content-Type, X-SEC-Token"
                )
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self):
            self.reply(204 if self.headers.get("Origin") in origins else 403, b"")

        def handle_request(self, write=False):
            try:
                self.connection.settimeout(4)
                path = urlparse(self.path)
                provided = self.headers.get("X-SEC-Token") or (
                    "" if write else parse_qs(path.query).get("token", [""])[0]
                )
                if not secrets.compare_digest(provided, token):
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
                    if path.path == "/":
                        self.reply(
                            200,
                            (ROOT / "panel.html").read_bytes(),
                            "text/html; charset=utf-8",
                        )
                        return
                    if path.path == "/api/introductions":
                        self.reply(200, voice.introduction_info())
                        return
                    if path.path == "/api/status":
                        self.reply(200, voice.info())
                        return
                else:
                    size = int(self.headers.get("Content-Length", "0"))
                    if (
                        not 0 < size <= (32768 if path.path == "/api/introductions" else 8192)
                        or self.headers.get_content_type() != "application/json"
                    ):
                        raise ValueError("请求格式无效")
                    body = json.loads(self.rfile.read(size))
                    if not isinstance(body, dict):
                        raise ValueError("请求必须是 JSON 对象")
                    if path.path == "/api/introductions":
                        self.reply(200, voice.configure_introductions(body))
                        return
                    if path.path == "/api/settings":
                        self.reply(200, voice.configure(body))
                        return
                    if path.path == "/api/stop":
                        voice.stop()
                        self.reply(200, dict(stopped=True))
                        return
                    if path.path == "/api/say":
                        self.reply(202, voice.enqueue(body.get("text"), body.get("id")))
                        return
                    if path.path == "/api/events":
                        self.reply(
                            202,
                            voice.enqueue(
                                describe(body),
                                body.get("id"),
                                body.get("kind") == "interrupted",
                                "external",
                            ),
                        )
                        return
                self.reply(404, dict(error="接口不存在"))
            except (ValueError, TypeError, KeyError) as exc:
                self.reply(400, dict(error=str(exc)))
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            except Exception:
                voice.log.exception("HTTP request failed")
                self.reply(500, dict(error="语音服务处理失败，请查看独立语音日志"))

        def do_GET(self):
            self.handle_request()

        def do_POST(self):
            self.handle_request(True)

    return Handler
