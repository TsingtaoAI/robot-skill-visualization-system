"""Inspection sidecar: camera -> evidence -> VLM -> speech. No movement API.

JSON IPC: settings/health and per-observation acknowledgements only. Navigation
owns all turning, obstacle checks, lease renewal and continuation decisions.
"""

from .records import ObservationRecords

from .camera_client import capture_frames
from .files import atomic
from .http_client import request, get_json
from .robot_bridge import Bridge

from .http import make_handler

from sec_common.lifecycle import WorkerGroup
from sec_common.telemetry import received_navigation, navigation_is_fresh

from .vlm_client import PROMPT, analyze_photos
from sec_common.config import load_config
import concurrent.futures
import fcntl
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import re
import signal
import threading
import time
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import yaml
from .photo_store import delete_photos, reconcile_interrupted
from .speech_text import utterance

ROOT = Path(__file__).resolve().parent


class Inspection:
    def __init__(self, cfg, token):
        self.cfg = cfg
        self.token = token
        self.data = ROOT / "data"
        self.data.mkdir(exist_ok=True)
        self.runs = self.data / "runs"
        self.runs.mkdir(exist_ok=True)
        self.records = ObservationRecords(self.runs)
        self.settings = dict(enabled=False, shots=3, revision=0)
        if (self.data / "settings.json").exists():
            self.settings.update(json.loads((self.data / "settings.json").read_text()))
        self.credentials = self.data / "credentials.json"
        source = yaml.safe_load(
            (ROOT.parent / "config/vlm_config.yaml").read_text()
        ).get("vlm", {})
        self.vlm = dict(
            model=source.get("model", "qwen3.8-flash"),
            base_url=source.get("base_url", ""),
            api_key="",
        )
        if self.credentials.exists():
            self.vlm.update(json.loads(self.credentials.read_text()))
        self.bridge = Bridge(cfg)
        self.lock = threading.RLock()
        self.closed = threading.Event()
        self.nav = {}
        self.error = None
        self.current = None
        self.future = None
        self.key = None
        self.finished = set()
        self.arrivals = set()
        self.pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="inspection-job"
        )
        self.busy_ids = set()
        self.last_health = 0
        self.report = None
        self.voice_url = "http://127.0.0.1:8904"
        self.log = logging.getLogger("sec_inspection")
        self.log.setLevel(logging.INFO)
        self.log.addHandler(
            RotatingFileHandler(
                self.data / "events.log",
                maxBytes=1000000,
                backupCount=2,
                encoding="utf-8",
            )
        )
        self._workers = WorkerGroup(
            self.closed, [("sec-inspection-monitor", self.monitor)]
        )

    def audit(self, event, **values):
        self.log.info(
            json.dumps(
                dict(event=event, wall_time=time.time(), **values), ensure_ascii=False
            )
        )

    def get_nav(self, require_fresh=True):
        started = time.monotonic()
        d = get_json("http://127.0.0.1:8902/api/status", self.token)
        nav = received_navigation(d.get("navigation") or {}, time.monotonic() - started)
        if require_fresh and not navigation_is_fresh(nav):
            raise RuntimeError("导航状态暂未更新")
        return nav

    def valid(self, obs):
        n = self.get_nav()
        o = n.get("inspection") or {}
        return (
            n
            if n.get("motion_enabled")
            and o.get("id") == obs["id"]
            and o.get("run_id") == obs["run_id"]
            and o.get("phase") == obs["phase"]
            and o.get("view_index") == obs["view_index"]
            else None
        )

    def info(self):
        with self.lock:
            nav = self.nav
            obs = nav.get("inspection") or {}
            recent = self.records.page()["items"]
            return dict(
                settings=dict(self.settings),
                model=self.vlm["model"],
                base_url=self.vlm["base_url"],
                key_configured=bool(self.vlm["api_key"]),
                error=self.error,
                current=self.current,
                observation=obs,
                active=bool(nav.get("motion_enabled")),
                runtime_supported=nav.get("inspection_revision")
                == "ring_three_views_20261013",
                busy_ids=sorted(self.busy_ids),
                localization_active=bool((nav.get("current") or {}).get("active")),
                recent=recent,
                coverage=dict(
                    shots=self.settings["shots"],
                    step_deg=360 // self.settings["shots"],
                    nominal_fov_deg=120,
                    conservative_fov_deg=72,
                    source="三方向快速环视；本机视角未经实测，不保证无缝360度覆盖",
                ),
            )

    def configure(self, body):
        if type(body.get("enabled")) is not bool or set(body) - {"enabled"}:
            raise ValueError("设置格式无效")
        if body["enabled"]:
            if not self.vlm["api_key"]:
                raise ValueError("请先填写 Qwen API Key")
            voice = get_json(self.voice_url + "/api/status", self.token)
            if not voice["settings"]["enabled"]:
                raise ValueError("请先开启语音播报")
            n = self.get_nav(require_fresh=False)
            if (n.get("current") or {}).get("active") and n.get(
                "inspection_revision"
            ) != "ring_three_views_20261013":
                raise ValueError("当前定位仍是旧程序，请结束定位后重新启动，再开启环视")
        with self.lock:
            updated = dict(
                self.settings,
                enabled=body["enabled"],
                revision=self.settings["revision"] + 1,
            )
            if updated["enabled"]:
                self.bridge.heartbeat()
                self.last_health = time.monotonic()
            self.bridge.settings(updated)
            self.settings = updated
            atomic(self.data / "settings.json", updated)
        return self.info()

    def list_records(self, query=None):
        with self.lock:
            result = self.records.page(query)
            result["busy_ids"] = sorted(self.busy_ids)
            return result

    def delete_photo_request(self, body):
        if set(body) != {"id", "files", "permanent"} or body.get("permanent") is not True:
            raise ValueError("必须明确确认永久删除")
        result = self.delete_batch({"items": [{"id": body["id"], "files": body["files"]}],
                                    "permanent": True}, records=False)
        if result["failed"]:
            raise ValueError(result["failed"][0]["error"])
        return result["deleted"][0]

    def delete_batch(self, body, records=False):
        key = "ids" if records else "items"
        if set(body) != {key, "permanent"} or body.get("permanent") is not True:
            raise ValueError("必须明确确认永久删除")
        items = body[key]
        if not isinstance(items, list) or not 1 <= len(items) <= 24:
            raise ValueError("每次请选择 1 至 24 组记录")
        if records:
            items = [{"id": identifier} for identifier in items]
        identifiers = []
        for item in items:
            if not isinstance(item, dict) or set(item) != ({"id"} if records else {"id", "files"}):
                raise ValueError("删除请求格式无效")
            identifier = item["id"]
            if not isinstance(identifier, str) or not re.fullmatch(r"obs_[0-9a-f]{20}", identifier):
                raise ValueError("观察记录标识无效")
            identifiers.append(identifier)
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("记录选择不能重复")
        try:
            nav = self.get_nav(require_fresh=False)
        except Exception:
            # Historical terminal records can be managed while the console is
            # offline. In-progress records remain protected below.
            nav = self.nav
        obs = nav.get("inspection") or {}
        fresh = navigation_is_fresh(nav)
        deleted, failed = [], []
        with self.lock:
            for item in items:
                identifier = item["id"]
                try:
                    if identifier in self.busy_ids or (
                        nav.get("motion_enabled") and obs.get("id") == identifier
                        and obs.get("phase") not in ("done", "cancelled")
                    ):
                        raise ValueError("本组正在采集或分析，任务结束后才能删除")
                    from .library import record_path
                    _, path = record_path(self.runs, identifier)
                    record = json.loads(path.read_text(encoding="utf-8"))
                    if not fresh and record.get("status") in ("capturing", "analyzing"):
                        raise ValueError("尚未确认本组任务已结束，请恢复控制台连接后再删除")
                    result = (self.records.delete_record(identifier) if records
                              else self.records.delete(identifier, item["files"]))
                    deleted.append(dict(result, id=identifier))
                    self.audit("record_deleted_permanently" if records else "photos_deleted_permanently",
                               id=identifier, count=result.get("deleted_photos", len(result.get("deleted", []))))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    failed.append(dict(id=identifier, error=str(exc)[:160]))
        return dict(deleted=deleted, failed=failed, permanent=True)

    def configure_vlm(self, body):
        if set(body) - {"api_key", "model"}:
            raise ValueError("不支持的配置字段")
        model = body.get("model", self.vlm["model"])
        if not isinstance(model, str) or not re.fullmatch(
            r"qwen[a-zA-Z0-9._-]{1,60}", model
        ):
            raise ValueError("模型名称无效")
        key = body.get("api_key", "")
        if not isinstance(key, str) or len(key) > 512 or any(c.isspace() for c in key):
            raise ValueError("API Key 格式无效")
        with self.lock:
            updated = dict(self.vlm, model=model)
            if key:
                updated["api_key"] = key
            if not updated["api_key"]:
                raise ValueError("请填写 API Key")
            atomic(self.credentials, updated, private=True)
            self.vlm = updated
        return dict(saved=True, model=model, key_configured=True)

    def speak(self, text, key):
        try:
            return get_json(
                self.voice_url + "/api/say", self.token, dict(text=text[:180], id=key)
            )
        except Exception as exc:
            self.audit("speech_unavailable", message=type(exc).__name__)
            return None

    def manifest(self, obs, nav):
        return self.records.manifest(obs, nav, self.settings["shots"])

    def capture(self, nav, obs):
        folder, manifest = self.manifest(obs, nav)
        image, meta, seq = capture_frames(self.token, request, get_json)
        now_nav = self.valid(obs)
        if not now_nav:
            raise RuntimeError("拍照任务已取消或切换")
        body = (now_nav.get("body") or {}).get("sport") or {}
        velocity = body.get("velocity", [9, 9])
        if (
            sum(v * v for v in velocity[:2]) > 0.05**2
            or abs(body.get("yaw_speed", 9)) > 0.08
        ):
            raise RuntimeError("拍照时机身尚未停稳")
        name = "view_%02d.jpg" % obs["view_index"]
        p = folder / name
        p.write_bytes(image)
        photo = dict(
            file=name,
            index=obs["view_index"],
            angle_deg=obs["angle_deg"],
            received_at=time.time(),
            frame_id=seq,
            preview_age_ms=meta.get("X-SEC-Frame-Age-Ms"),
            map_pose=now_nav.get("pose"),
            timestamp_kind="preview_received_not_camera_exposure",
            resolution="960x540",
        )
        manifest["photos"] = [
            q for q in manifest["photos"] if q["index"] != photo["index"]
        ] + [photo]
        manifest["capture_complete"] = len(manifest["photos"]) == manifest.get(
            "planned_shots", 6
        )
        manifest["coverage_complete"] = (
            manifest["capture_complete"] and manifest.get("planned_shots", 6) == 6
        )
        atomic(folder / "manifest.json", manifest)
        self.audit("photo_saved", id=obs["id"], index=photo["index"])

    def model_call(self, photos, context):
        with self.lock:
            cfg = dict(self.vlm)
        return analyze_photos(cfg, photos, context)

    def analyze(self, nav, obs):
        folder, manifest = self.manifest(obs, nav)
        manifest.update(status="analyzing", warnings=obs.get("warnings", []))
        atomic(folder / "manifest.json", manifest)
        photos = [
            ((folder / p["file"]).read_bytes(), p["angle_deg"])
            for p in sorted(manifest["photos"], key=lambda p: p["index"])
        ]
        if not photos:
            raise RuntimeError("本航点没有可分析的照片")
        result = self.model_call(
            photos,
            "已拍%d/%d个方向，不保证无缝360度覆盖。%s"
            % (
                len(photos),
                manifest.get("planned_shots", 6),
                "；".join(obs.get("warnings", [])),
            ),
        )
        manifest.update(result, status="completed", finished_at=time.time())
        atomic(folder / "manifest.json", manifest)
        if not self.valid(obs):
            return
        text = utterance(
            obs["goal"]["name"], result, len(photos) < manifest.get("planned_shots", 6)
        )
        speech = self.speak(text, "describe-" + obs["id"])
        manifest["speech"] = {
            "id": speech["id"] if speech else None,
            "text": text,
            "status": "queued" if speech else "failed",
            "error": None if speech else "语音服务不可用",
        }
        atomic(folder / "manifest.json", manifest)
        # Brief spoken summary; full model detail remains in the observation record.
        until = time.monotonic() + 20
        while speech and time.monotonic() < until and not self.closed.wait(0.4):
            if not self.valid(obs):
                return
            try:
                voice = get_json(self.voice_url + "/api/status", self.token)
                records = [
                    e
                    for e in voice["history"]
                    if e["id"] == speech["id"]
                    and e["status"]
                    in ("played", "failed", "cancelled", "expired", "dropped")
                ]
                if records:
                    manifest["speech"].update(
                        status=records[-1]["status"], error=records[-1].get("error")
                    )
                    atomic(folder / "manifest.json", manifest)
                    break
            except Exception:
                break

    def refresh_speech_records(self):
        if time.monotonic() - getattr(self, "last_speech_poll", 0) < 1:
            return
        self.last_speech_poll = time.monotonic()
        with self.lock:
            pending = []
            for path in sorted(
                self.runs.glob("*/manifest.json"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )[:12]:
                try:
                    record = json.loads(path.read_text())
                except (OSError, ValueError):
                    continue
                speech = record.get("speech")
                if (
                    isinstance(speech, dict)
                    and speech.get("status") == "queued"
                    and record["id"] not in self.busy_ids
                ):
                    pending.append(path)
        if not pending:
            return
        try:
            history = get_json(self.voice_url + "/api/status", self.token)["history"]
        except Exception:
            return
        with self.lock:
            for path in pending:
                try:
                    record = json.loads(path.read_text())
                except (OSError, ValueError):
                    # A completed record may be deleted while history loads.
                    # Do not recreate it or interrupt observation monitoring.
                    continue
                speech = record.get("speech")
                if (
                    not isinstance(speech, dict)
                    or speech.get("status") != "queued"
                    or record["id"] in self.busy_ids
                ):
                    continue
                matches = [
                    e
                    for e in history
                    if e["id"] == speech.get("id")
                    and e["status"]
                    in ("played", "failed", "cancelled", "expired", "dropped")
                ]
                if matches:
                    speech.update(
                        status=matches[-1]["status"], error=matches[-1].get("error")
                    )
                    atomic(path, record)

    def job(self, nav, obs):
        ok = False
        error = None
        try:
            if obs["phase"] == "capture":
                self.capture(nav, obs)
            else:
                self.analyze(nav, obs)
            ok = True
        except Exception as exc:
            error = str(exc)[:160]
            self.audit("job_failed", id=obs["id"], phase=obs["phase"], error=error)
            folder, manifest = self.manifest(obs, nav)
            manifest.update(
                status="partial" if manifest["photos"] else "failed",
                error=error,
                warnings=obs.get("warnings", []),
            )
            atomic(folder / "manifest.json", manifest)
            if obs["phase"] == "analyze":
                try:
                    if self.valid(obs):
                        self.speak(
                            "已到达"
                            + obs["goal"]["name"]
                            + "。"
                            + ("照片已保留" if manifest["photos"] else "未获取有效照片")
                            + "，环境分析未完成。",
                            "analysis-failed-" + obs["id"],
                        )
                except Exception:
                    pass
        finally:
            try:
                self.bridge.acknowledge(nav, obs, ok, error)
            except Exception as exc:
                self.audit("ack_failed", message=type(exc).__name__)
            finally:
                with self.lock:
                    self.busy_ids.discard(obs["id"])

    def monitor(self):
        while not self.closed.wait(0.5):
            try:
                if self.settings["enabled"] and time.monotonic() - self.last_health > 2:
                    self.bridge.heartbeat()
                    self.last_health = time.monotonic()
                self.refresh_speech_records()
                nav = self.get_nav(require_fresh=False)
                self.nav = nav
                obs = nav.get("inspection") or {}
                self.error = None
                with self.lock:
                    for identifier in self.records.reconcile(nav, self.busy_ids):
                        self.audit("observation_interrupted", id=identifier)
                if not nav.get("motion_enabled") or not obs.get("id"):
                    self.current = None
                    continue
                if not navigation_is_fresh(nav):
                    raise RuntimeError("导航状态暂未更新")
                if obs.get("phase") in ("done", "cancelled"):
                    self.current = None
                    continue
                self.current = obs
                if obs["id"] not in self.arrivals:
                    self.arrivals.add(obs["id"])
                    self.manifest(obs, nav)
                    # Same arrival event ID as the speech observer: prevent duplicate arrival.
                    arrival_key = (
                        str((nav.get("current") or {}).get("id"))
                        + ":"
                        + str(obs["run_id"])
                        + ":"
                        + str(obs.get("lap", 1))
                        + ":"
                        + str(obs["goal"].get("id"))
                    )
                    self.speak(
                        "已到达" + obs["goal"]["name"] + "，开始环视拍照。", arrival_key
                    )
                if obs["phase"] not in ("capture", "analyze"):
                    continue
                key = (obs["id"], obs["phase"], obs["view_index"])
                if key in self.finished or self.future and not self.future.done():
                    continue
                with self.lock:
                    self.busy_ids.add(obs["id"])
                    self.finished.add(key)
                    try:
                        self.future = self.pool.submit(self.job, nav, dict(obs))
                    except Exception:
                        self.busy_ids.discard(obs["id"])
                        self.finished.discard(key)
                        raise
                if len(self.finished) > 2048:
                    self.finished = {key}
                if len(self.arrivals) > 1024:
                    self.arrivals = {obs["id"]}
            except Exception as exc:
                self.error = str(exc)[:140]

    def start(self):
        self._workers.start()

    def close(self, timeout=3.0):
        pending = self._workers.close(timeout)
        self.pool.shutdown(wait=False, cancel_futures=True)
        return pending


def main():
    cfg = load_config(ROOT / "config.json", "inspection")
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    lock = (data / "service.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    token = json.loads(Path(cfg["token_file"]).read_text())["token"]
    worker = Inspection(cfg, token)
    server = None
    try:
        origins = {
            f"http://{host}:{port}"
            for host in [cfg["public_host"], "127.0.0.1", "localhost"]
            for port in [8902, 8904, 8905]
        }
        Handler = make_handler(worker, token, origins, ROOT)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *args: (_ for _ in ()).throw(KeyboardInterrupt()))
        server = ThreadingHTTPServer((cfg.get("bind", "0.0.0.0"), 8905), Handler)
        worker.start()
        print("SEC_INSPECTION_READY 8905", flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        worker.close()
        if server is not None:
            server.server_close()
        lock.close()


if __name__ == "__main__":
    main()
