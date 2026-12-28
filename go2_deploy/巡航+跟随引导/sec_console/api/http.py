"""HTTP authentication, parsing and response encoding for the SEC console.

Creating a handler class opens no socket and starts no background work.
"""

import gzip
import json
import secrets
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Type
from urllib.parse import parse_qs, unquote, urlparse

from ..storage import ApiError
from .routes import ConsoleApi


def make_handler(api: ConsoleApi, data: Path) -> Type[BaseHTTPRequestHandler]:
    """Bind services to the existing HTTP protocol without starting a server."""
    token = api.token

    class Handler(BaseHTTPRequestHandler):

        def log_message(self, *args):
            pass

        def reply(self, status, value, kind="application/json", filename=None):
            raw = (
                json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
                if kind == "application/json"
                else value
            )
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            if filename:
                self.send_header(
                    "Content-Disposition", 'attachment; filename="' + filename + '"'
                )
            if (
                len(raw) > 1000
                and "gzip" in self.headers.get("Accept-Encoding", "")
                and (kind != "application/zip")
            ):
                raw = gzip.compress(raw, compresslevel=2)
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def body(self):
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                raise ApiError(415, "json_required", "请求必须是 JSON")
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise ApiError(400, "invalid_length", "无效请求长度")
            if not 0 < n <= 256000:
                raise ApiError(413, "body_limit", "请求过大或为空")
            try:
                v = json.loads(self.rfile.read(n))
            except (ValueError, UnicodeDecodeError):
                raise ApiError(400, "invalid_json", "JSON 格式错误")
            if not isinstance(v, dict):
                raise ApiError(400, "object_required", "请求必须是对象")
            return v

        def auth(self, write=False):
            t = (
                self.headers.get("X-SEC-Token", "")
                if write
                else self.headers.get("X-SEC-Token")
                or parse_qs(urlparse(self.path).query).get("token", [""])[0]
            )
            if not secrets.compare_digest(t, token):
                raise ApiError(401, "unauthorized", "访问链接无效或缺少访问令牌")
            if (
                write
                and self.headers.get("Origin")
                and (
                    urlparse(self.headers["Origin"]).netloc != self.headers.get("Host")
                )
            ):
                raise ApiError(403, "origin_mismatch", "拒绝跨站操作")

        def dispatch(self, method):
            write = method != "GET"
            self.auth(write)
            path = unquote(urlparse(self.path).path)
            body = self.body() if write else None
            response = api.dispatch(method, path, body)
            return self.reply(
                response.status, response.value, response.kind, response.filename
            )

        def handle_method(self, method):
            try:
                self.dispatch(method)
            except ApiError as e:
                self.reply(e.status, dict(error=dict(code=e.code, message=str(e))))
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                with (data / "errors.log").open("a") as f:
                    f.write(str(time.time()) + " " + repr(e) + "\n")
                self.reply(
                    500,
                    dict(
                        error=dict(
                            code="internal_error",
                            message="操作失败，详细原因已记录到控制台日志",
                        )
                    ),
                )

        def do_GET(self):
            self.handle_method("GET")

        def do_POST(self):
            self.handle_method("POST")

        def do_PUT(self):
            self.handle_method("PUT")

        def do_PATCH(self):
            self.handle_method("PATCH")

        def do_DELETE(self):
            self.handle_method("DELETE")

    return Handler
