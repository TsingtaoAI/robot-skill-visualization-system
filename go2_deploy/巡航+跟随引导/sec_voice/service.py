"""Independent audio sidecar. Only GETs navigation state; cannot issue motion commands."""

from .http import make_handler

from sec_common.lifecycle import WorkerGroup
from sec_common.telemetry import navigation_is_fresh

from .audio_transport import play_remote, terminate
from sec_common.config import load_config
import argparse
import collections
import fcntl
import io
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from urllib.parse import parse_qs, urlparse
import uuid
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from .phrases import clean, describe, NavigationEvents
from .introductions import validate as validate_introductions, select as select_introduction

ROOT = Path(__file__).resolve().parent


def fetch(url, token=None, body=None, timeout=3):
    headers = {"X-SEC-Token": token} if token else {}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode() if body is not None else None,
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read(4000000)


class Voice:
    def __init__(self, cfg, token):
        self.cfg, self.token = cfg, token
        self.data = ROOT / "data"
        self.data.mkdir(exist_ok=True)
        self.settings_path = self.data / "settings.json"
        self.settings = dict(enabled=False, auto_navigation=True)
        if self.settings_path.exists():
            self.settings.update(json.loads(self.settings_path.read_text()))
        self.cv = threading.Condition(threading.RLock())
        self.queue = collections.deque()
        self.seen = collections.OrderedDict()
        self.history = collections.deque(maxlen=30)
        self.current = None
        self.generation = 0
        self.proc = None
        self.closed = threading.Event()
        self.engine = None
        self.engine_log = None
        self.error = None
        self.observer_error = None
        self.baseline = 0
        self.introductions = None
        self.introduction_revision = 0
        self.last_event = None
        self.log = logging.getLogger("sec_voice")
        handler = RotatingFileHandler(
            self.data / "events.jsonl",
            maxBytes=1000000,
            backupCount=2,
            encoding="utf-8",
        )
        self.log.addHandler(handler)
        self.log.setLevel(logging.INFO)
        self._workers = WorkerGroup(
            self.closed,
            [("sec-voice-playback", self.worker), ("sec-voice-observer", self.observe)],
        )

    def record(self, item, status, error=None):
        entry = dict(
            id=item["id"],
            text=item["text"],
            status=status,
            error=error,
            wall_time=time.time(),
        )
        with self.cv:
            self.history.append(entry)
        self.log.info(json.dumps(entry, ensure_ascii=False))

    def info(self):
        with self.cv:
            return dict(
                settings=dict(self.settings),
                queued=len(self.queue),
                current=self.current,
                history=list(self.history)[-8:],
                error=self.error,
                observer_error=self.observer_error,
                engine_running=self.engine is not None and self.engine.poll() is None,
                integration="read_only_navigation_observer",
                last_event=self.last_event,
            )

    def introduction_info(self):
        with self.cv:
            return dict(enabled=self.introductions is not None, config=self.introductions,
                        voice_enabled=self.settings['enabled'], auto_navigation=self.settings['auto_navigation'])

    def configure_introductions(self, body):
        if type(body.get('enabled')) is not bool:
            raise ValueError('介绍开关必须为布尔值')
        config = validate_introductions(body.get('plan')) if body['enabled'] else None
        with self.cv:
            if config and not (self.settings['enabled'] and self.settings['auto_navigation']):
                raise ValueError('请先在语音页面开启语音和自动导航播报')
            self.introductions = config
            self.introduction_revision += 1
            self.baseline += 1
            kept = collections.deque()
            for item in self.queue:
                if item.get('source') == 'introduction':
                    self.record(item, 'cancelled', '到点介绍配置已变化')
                else:
                    kept.append(item)
            self.queue = kept
            if self.current and self.current.get('source') == 'introduction':
                terminate(self.proc)
            return self.introduction_info()

    def configure(self, body):
        if (
            not body
            or set(body) - {"enabled", "auto_navigation"}
            or any(type(v) is not bool for v in body.values())
        ):
            raise ValueError("设置必须是 enabled / auto_navigation 布尔值")
        with self.cv:
            self.settings.update(body)
            self.baseline += 1
            temp = self.settings_path.with_suffix(".tmp")
            temp.write_text(json.dumps(self.settings))
            temp.replace(self.settings_path)
            if not self.settings["enabled"] or not self.settings["auto_navigation"]:
                self.stop()
        return self.info()

    def enqueue(self, text, key=None, urgent=False, source="manual"):
        if not isinstance(text, str) or not text.strip() or len(text) > 180:
            raise ValueError("请输入 1–180 字的播报内容")
        if key is not None and (not isinstance(key, str) or len(key) > 180):
            raise ValueError("事件编号格式不正确")
        text = clean(text)
        if not text:
            raise ValueError("播报内容为空")
        key = key or uuid.uuid4().hex
        with self.cv:
            if not self.settings["enabled"]:
                raise ValueError("请先开启语音播报")
            if key in self.seen:
                return dict(id=key, duplicate=True)
            if urgent:
                self.stop()
            if len(self.queue) >= 8:
                self.record(self.queue.popleft(), "dropped", "队列已满，丢弃旧播报")
            item = dict(
                id=key,
                text=text,
                source=source,
                introduction_revision=self.introduction_revision if source == 'introduction' else None,
                expires=time.monotonic() + 20,
                generation=self.generation,
            )
            self.seen[key] = True
            while len(self.seen) > 512:
                self.seen.popitem(last=False)
            self.queue.append(item)
            self.record(item, "queued")
            self.cv.notify_all()
        return dict(id=key, duplicate=False)

    def stop(self):
        with self.cv:
            self.generation += 1
            while self.queue:
                self.record(self.queue.popleft(), "cancelled")
            # SSH termination closes remote stdin; the dedicated receiver terminates its aplay.
            terminate(self.proc)
            self.cv.notify_all()

    def valid(self, item):
        return (
            not self.closed.is_set()
            and self.settings["enabled"]
            and item["generation"] == self.generation
            and (item.get('source') != 'introduction' or (
                self.introductions is not None and item.get('introduction_revision') == self.introduction_revision))
            and time.monotonic() < item["expires"]
        )

    def ensure_engine(self):
        if self.engine is not None and self.engine.poll() is None:
            return
        port = self.cfg["tts_port"]
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError("SEC 合成端口已被其他进程占用")
        if self.engine_log:
            self.engine_log.close()
        log = self.data / "piper.log"
        if log.exists() and log.stat().st_size > 2000000:
            log.replace(log.with_suffix(".previous.log"))
        self.engine_log = log.open("ab")
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        self.engine = subprocess.Popen(
            [
                str(ROOT / ".venv/bin/python"),
                "-B",
                "-m",
                "piper.http_server",
                "-m",
                "zh_CN-huayan-medium",
                "--data-dir",
                str(ROOT / "voices"),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ],
            env=env,
            stdout=self.engine_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        until = time.monotonic() + 25
        while time.monotonic() < until and not self.closed.is_set():
            if self.engine.poll() is not None:
                raise RuntimeError("SEC 中文合成服务启动失败，查看 piper.log")
            try:
                fetch(self.tts_url + "/voices", timeout=0.5)
                return
            except Exception:
                self.closed.wait(0.25)
        terminate(self.engine)
        raise RuntimeError("SEC 中文合成服务启动超时")

    @property
    def tts_url(self):
        return "http://127.0.0.1:" + str(self.cfg["tts_port"])

    def synthesize(self, text):
        self.ensure_engine()
        wav = fetch(self.tts_url + "/synthesize", body={"text": text}, timeout=20)
        with wave.open(io.BytesIO(wav)) as audio:
            duration = audio.getnframes() / audio.getframerate()
        if not 0 < duration <= 30 or len(wav) > 3000000:
            raise ValueError("语句音频超过 30 秒，请缩短内容")
        return wav

    def play(self, wav, item):
        return play_remote(self, wav, item)

    def worker(self):
        while not self.closed.is_set():
            with self.cv:
                if not self.queue:
                    self.cv.wait(0.5)
                    continue
                item = self.queue.popleft()
                if not self.valid(item):
                    self.record(item, "expired")
                    continue
                self.current = dict(
                    id=item["id"], text=item["text"], phase="synthesizing", source=item.get("source")
                )
            try:
                wav = self.synthesize(item["text"])
                with self.cv:
                    if not self.valid(item):
                        self.record(item, "cancelled")
                        continue
                    self.current["phase"] = "playing"
                done = self.play(wav, item)
                self.record(item, "played" if done else "cancelled")
                if done:
                    self.error = None
            except Exception as exc:
                with self.cv:
                    cancelled = (item["generation"] != self.generation or
                                 (item.get("source") == "introduction" and not self.valid(item)))
                if cancelled:
                    self.record(item, "cancelled")
                else:
                    self.error = str(exc)
                    self.record(item, "failed", self.error)
            finally:
                with self.cv:
                    self.current = None

    def observe(self):
        adapter = NavigationEvents()
        baseline = -1
        names = {}
        map_key = None
        url = "http://127.0.0.1:" + str(self.cfg["console_port"])
        while not self.closed.wait(1):
            with self.cv:
                enabled = self.settings["enabled"] and self.settings["auto_navigation"]
                generation = self.generation
                introduction_config = self.introductions
                introduction_revision = self.introduction_revision
                if baseline != self.baseline:
                    adapter.reset()
                    baseline = self.baseline
            if not enabled:
                adapter.reset()
                continue
            try:
                started = time.monotonic()
                data = json.loads(fetch(url + "/api/status", self.token))
                nav = data.get("navigation") or {}
                if not navigation_is_fresh(nav, time.monotonic() - started):
                    adapter.reset()
                    self.observer_error = "导航状态暂无新鲜数据"
                    continue
                mid = nav.get("map_id") or (nav.get("current") or {}).get("map_id")
                if mid and mid != map_key:
                    doc = json.loads(
                        fetch(url + "/api/maps/" + mid + "/waypoints", self.token)
                    )
                    names = {p["id"]: p["name"] for p in doc.get("waypoints", [])}
                    map_key = mid
                if not navigation_is_fresh(nav, time.monotonic() - started):
                    adapter.reset()
                    self.observer_error = "导航状态暂无新鲜数据"
                    continue
                events = adapter.update(nav)
                intro_doc, intro_meta = {}, {}
                if introduction_config and introduction_config['map_id'] == mid and any(e['kind'] in ('arrival','completed') for e in events):
                    try:
                        intro_doc = json.loads(fetch(url + '/api/maps/' + mid + '/waypoints', self.token))
                        intro_meta = json.loads(fetch(url + '/api/maps/' + mid, self.token))
                    except Exception:
                        intro_doc, intro_meta = {}, {}
                if not navigation_is_fresh(nav, time.monotonic() - started):
                    adapter.reset()
                    continue
                for event in events:
                    if event.get("waypoint_id"):
                        event["name"] = names.get(event["waypoint_id"], "航点")
                    with self.cv:
                        if (
                            not self.settings["enabled"]
                            or not self.settings["auto_navigation"]
                            or generation != self.generation
                        ):
                            break
                        introduction = (select_introduction(introduction_config, event, nav, intro_doc, intro_meta)
                            if introduction_revision == self.introduction_revision else None)
                        self.enqueue(
                            introduction or describe(event),
                            event["id"],
                            event["kind"] == "interrupted",
                            "introduction" if introduction else "navigation",
                        )
                        self.last_event = event["kind"]
                self.observer_error = None
            except Exception as exc:
                adapter.reset()
                self.observer_error = "导航事件读取失败：" + str(exc)[:120]

    def start(self):
        self._workers.start()

    def close(self, timeout=3.0):
        self.closed.set()
        self.stop()
        terminate(self.engine)
        return self._workers.close(timeout)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "config.json"))
    args = parser.parse_args()
    cfg = load_config(args.config, "voice")
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    lock = (data / "service.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    token = json.loads(Path(cfg["token_file"]).read_text())["token"]
    voice = Voice(cfg, token)
    server = None
    try:
        origins = {
            f"http://{host}:{port}"
            for host in [cfg["public_host"], "127.0.0.1", "localhost"]
            for port in [cfg["port"], cfg["console_port"]]
        }
        Handler = make_handler(voice, token, origins, ROOT)
        server = ThreadingHTTPServer((cfg.get("bind", "0.0.0.0"), cfg["port"]), Handler)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()))
        voice.start()
        print("SEC_VOICE_READY", cfg["port"], flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        voice.close()
        if server is not None:
            server.server_close()
        lock.close()


if __name__ == "__main__":
    main()
