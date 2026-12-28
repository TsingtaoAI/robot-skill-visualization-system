"""HTTP adapter preserving this service's existing wire contract."""

import json, re, secrets, time
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs, urlparse


def make_handler(camera, token, origins):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send_meta(self, status, kind, length, extra=None):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(length))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Vary", "Origin")
            origin = self.headers.get("Origin")
            if origin in origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header(
                    "Access-Control-Expose-Headers",
                    "X-SEC-Frame-Id, X-SEC-Frame-Age-Ms, X-SEC-Source-FPS, X-SEC-Frame-Wait-Ms",
                )
            for k, v in (extra or {}).items():
                self.send_header(k, str(v))
            self.end_headers()

        def do_GET(self):
            try:
                self.connection.settimeout(3)
                q = parse_qs(urlparse(self.path).query)
                path = urlparse(self.path).path
                supplied = self.headers.get("X-SEC-Token") or q.get("token", [""])[0]
                if not secrets.compare_digest(supplied, token):
                    self.send_meta(401, "text/plain", 0)
                    return
                if path == "/status":
                    body = json.dumps(camera.info(), ensure_ascii=False).encode()
                    self.send_meta(200, "application/json", len(body))
                    self.wfile.write(body)
                    return
                if path != "/frame":
                    self.send_meta(404, "text/plain", 0)
                    return
                try:
                    after = int(q.get("after", ["-1"])[0])
                except ValueError:
                    self.send_meta(400, "text/plain", 0)
                    return
                photo=q.get('quality',[''])[0]=='photo'
                began=time.monotonic()
                result = camera.frame(after,photo=True) if photo else camera.frame(after)
                waited_ms=int((time.monotonic()-began)*1000)
                if result is None:
                    self.send_meta(204, "image/jpeg", 0)
                    return
                jpg, seq, age, fps = result
                self.send_meta(
                    200,
                    "image/jpeg",
                    len(jpg),
                    {
                        "X-SEC-Frame-Id": seq,
                        "X-SEC-Frame-Age-Ms": round(age * 1000),
                        "X-SEC-Source-FPS": fps,
                        "X-SEC-Frame-Wait-Ms": waited_ms,
                    },
                )
                self.wfile.write(jpg)
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                pass

    return Handler
