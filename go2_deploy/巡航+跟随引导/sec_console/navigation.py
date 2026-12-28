"""Workstation adapter for SEC single-waypoint navigation."""

from sec_common.lifecycle import WorkerGroup
from .motion_preflight import check_motion_mode

import json, math, shlex, threading, time, uuid
from .storage import ApiError, atomic
from .resume import validate_initial_pose
from .heartbeat import HeartbeatRelay
from .telemetry_stream import TelemetryReader, poll_delay, worker_code
from .status_evidence import navigation_evidence, session_matches
from sec_slam2d.nav_config import speed_profile, SPEED_LIMITS
from sec_common.guidance_policy import OBSERVATION_SECONDS, guest_speed_profile


def restored_snapshot(cached):
    return {
        k: v
        for k, v in cached.items()
        if k
        not in (
            "available",
            "current",
            "speed_settings",
            "starting_request",
            "heartbeat_relay",
            "telemetry_age_s",
            "status_evidence",
            "last_known",
        )
    }


class Navigation:
    def __init__(self, robot, *, autostart=True):
        self.r = robot
        self.current_path = robot.store.root / "navigation_current.json"
        self.current = (
            json.loads(self.current_path.read_text())
            if self.current_path.exists()
            else None
        )
        self.snapshot = {}
        self.snapshot_received = None
        self.snapshot_age = None
        self.snapshot_boot_id = None
        self.display_frame = None
        self.display_received = None
        if self.current and not session_matches(self.current, getattr(robot, "remote", None)):
            self.current = dict(self.current, active=False, ended_reason="source_mismatch")
        self.lock = threading.RLock()
        self.audit_lock = threading.Lock()
        self.browser_sequence = 0
        self.last_browser = 0.0
        self.browser_view_ok = False
        self.browser_run = None
        self.starting = False
        self.guidance_id = None
        self.guidance_until = 0.0
        self.stop_epoch = 0
        self.snapshot_path = robot.store.root / "navigation_last_snapshot.json"
        self.last_archive = 0.0
        if self.snapshot_path.exists():
            cached = json.loads(self.snapshot_path.read_text())
            if self.current and cached.get("session_id") == self.current.get("id"):
                self.snapshot = restored_snapshot(cached)
        self.settings_path = robot.store.root / "navigation_settings.json"
        saved = (
            json.loads(self.settings_path.read_text())
            if self.settings_path.exists()
            else {}
        )
        self.settings = dict(
            speed_profile(saved if saved else None), revision=saved.get("revision", 0)
        )
        self.telemetry = TelemetryReader(robot.host, worker_code(robot.remote + "/live_sessions")) if getattr(robot,'transport',None) is not None and getattr(robot,'host',None) else None
        self.heartbeat_relay = HeartbeatRelay(robot, self.heartbeat_source)
        self._workers = WorkerGroup(
            robot.shutdown, [("sec-navigation-poll", self.poll)]
        )
        if autostart:
            self.start_workers()

    def start_workers(self):
        self.heartbeat_relay.start()
        self._workers.start()

    def close(self, timeout=3.0):
        deadline = time.monotonic() + max(0.0, timeout)
        pending = self._workers.close(timeout)
        if self.telemetry is not None:self.telemetry.close()
        return pending + self.heartbeat_relay.close(
            max(0.0, deadline - time.monotonic())
        )

    def active(self):
        return bool(self.current and self.current.get("active"))

    def audit(self, event, **values):
        with self.audit_lock:
            path = self.r.store.root / "diagnostics/navigation_audit.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > 5_000_000:
                path.replace(path.with_suffix(".previous.jsonl"))
            row = dict(
                event=event,
                wall_time=time.time(),
                session_id=(self.current or {}).get("id"),
            )
            row.update(values)
            with path.open("a") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def status(self):
        with self.lock:
            age = None
            if self.snapshot_received is not None and self.snapshot_age is not None:
                age = self.snapshot_age + max(0.0, time.monotonic() - self.snapshot_received)
            evidence = navigation_evidence(
                self.current, self.snapshot, age, self.snapshot_received,
                getattr(self, "snapshot_boot_id", None), getattr(self.r, "remote", None),
            )
            view = dict(self.snapshot)
            if evidence["freshness"] != "fresh":
                view.update(state="unknown" if self.current else "idle", motion_enabled=None,
                            message=evidence["reason"])
                # Legacy media readers use wall_time as a validity signal.
                # Keep the original timestamp only in explicitly historical data.
                view.pop("wall_time", None)
                for key in ("localization", "alignment", "body"):
                    if isinstance(view.get(key), dict):
                        view[key] = dict(view[key], ready=None)
            return dict(
                available=True,
                current=dict(self.current) if self.current else None,
                **view,
                telemetry_age_s=age,
                status_evidence=evidence,
                last_known={k: self.snapshot.get(k) for k in ("state", "message", "wall_time", "motion_enabled")},
                speed_settings=self.speed_settings(),
                starting_request=self.starting,
                heartbeat_relay=dict(self.heartbeat_relay.summary),
            )

    def speed_settings(self):
        with self.lock:
            return dict(self.settings, limits=SPEED_LIMITS)

    def save_speed_settings(self, body):
        try:
            profile = speed_profile(body)
        except ValueError as exc:
            raise ApiError(400, "invalid_speed", str(exc))
        with self.lock:
            if (
                self.starting
                or self.snapshot.get("motion_enabled")
                or self.snapshot.get("state") in ("configuring", "verifying")
            ):
                raise ApiError(
                    409, "navigation_busy", "请先停止导航或等待到点检查，再调整速度"
                )
            if (
                type(body.get("revision")) is not int
                or body["revision"] != self.settings["revision"]
            ):
                raise ApiError(
                    409, "settings_conflict", "速度设置已变化，请刷新页面后重试"
                )
            value = dict(profile, revision=self.settings["revision"] + 1)
            atomic(self.settings_path, value)
            self.settings = value
            return self.speed_settings()

    def hint(self, mid):
        report = json.loads((self.r.store.path(mid) / "save_report.json").read_text())
        pose = report.get("final_pose_map")
        return dict(
            map_id=mid,
            initial_pose=(
                None
                if not pose
                else dict(frame="map", x=pose[0], y=pose[1], yaw=pose[2])
            ),
            message="这是保存地图时的位置，仅在机器狗仍在原处时使用；否则请在地图上重新指定。",
        )

    def start_localization(self, body):
        mode = body.get("localization_mode", "manual")
        if mode not in ("auto", "manual"):
            raise ApiError(
                422, "invalid_localization_mode", "请选择自动定位或粗略指定位置"
            )
        meta = self.r.store.get(body.get("map_id"))
        pose = (
            None
            if mode == "auto"
            else validate_initial_pose(
                self.r.store, meta["id"], body.get("initial_pose")
            )
        )
        req = dict(parent_map_id=meta["id"], name="单航点定位", initial_pose=pose)
        req["localization_mode"] = mode
        with self.r.lock:
            if self.active():
                raise ApiError(
                    409, "navigation_active", "请先结束当前定位，再切换地图或初始位置"
                )
            if self.r.current and self.r.current.get("phase") in (
                "starting",
                "mapping",
                "stopping",
                "saving",
                "localizing",
                "awaiting_confirmation",
                "resuming",
            ):
                raise ApiError(409, "mapping_active", "请先停止并保存建图")

            def work():
                self.r.python(
                    "from pathlib import Path;import sys;p=Path("
                    + repr(self.r.remote)
                    + ");sys.path.insert(0,str(p));f=p/'sec_slam2d/amcl_support.py';assert f.exists(),'新版定位程序尚未部署到机器狗';from sec_slam2d.amcl_support import REVISION;assert REVISION=='beam_skip_20261012','机器狗定位程序版本不匹配';import sec_slam2d.nav_runtime as runtime;assert getattr(runtime,'CONTROL_REVISION',None) in ('patrol_20261012','nav2_owner_20261028'),'请先将多点巡航更新部署到机器狗';assert Path('/opt/ros/foxy/lib/nav2_amcl/amcl').is_file(),'机器狗缺少 nav2_amcl 组件'"
                )
                self.r.python(
                    "from pathlib import Path;import fcntl;p=Path("
                    + repr(self.r.remote + "/live_sessions")
                    + ");p.mkdir(exist_ok=True);f=open(p/'live.lock','a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)"
                )
                sid = (
                    "nav_"
                    + time.strftime("%Y%m%d_%H%M%S", time.gmtime())
                    + "_"
                    + uuid.uuid4().hex[:6]
                )
                session = self.r.remote + "/live_sessions/" + sid
                self.r.put(
                    session + "/upstream_slam.yaml",
                    (self.r.base / "mapping_parameters.yaml").read_bytes(),
                )
                with self.r.store.lock:
                    source = self.r.store.path(req["parent_map_id"])
                    grid = (source / "occupancy_grid.json").read_bytes()
                # AMCL uses the occupancy grid; pose graphs belong to mapping resume.
                self.r.put(session + "/parent_map/occupancy_grid.json", grid)
                req["navigation_only"] = True
                self.r.put(session + "/resume.json", json.dumps(req).encode())
                self.r.put(
                    session + "/navigation.json",
                    json.dumps(
                        dict(
                            map_id=req["parent_map_id"],
                            speeds=speed_profile(self.speed_settings()),
                        )
                    ).encode(),
                )
                with self.lock:
                    self.current = dict(
                        id=sid,
                        session=session,
                        map_id=req["parent_map_id"],
                        active=True,
                        robot_boot_id=self.r.operation.get("robot_boot_id"),
                    )
                    self.snapshot = dict(state="starting", motion_enabled=False)
                    self.snapshot_received = None
                    self.snapshot_age = None
                    self.snapshot_boot_id = None
                    atomic(self.current_path, self.current)
                launch = (
                    "import subprocess;from pathlib import Path;p=Path("
                    + repr(session)
                    + ");log=open(p/'nav_launcher.log','wb');proc=subprocess.Popen(['python3','-B','-m','sec_slam2d.nav_runtime','--session',str(p)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);(p/'nav_runtime.pid').write_text(str(proc.pid));print(proc.pid)"
                )
                self.r.ssh(self.r.env() + "python3 -B -c " + shlex.quote(launch))
                return dict(session_id=sid, message="正在恢复地图定位，不会自动行走")

            return self.r.begin("start_localization", work)

    def display_status(self):
        """Only the canvas reads this; commands and media retain status()."""
        with self.lock:
            status = self.status()
            frame = self.display_frame
            cur = self.current or {}
            if (not cur.get("active") or status["status_evidence"]["freshness"] != "fresh"
                    or not frame or self.display_received is None):
                return dict(available=False)
            packet = frame["packet"]
            if (packet.get("session_id") != cur.get("id")
                    or packet.get("map_id") != cur.get("map_id")
                    or packet.get("boot_id") != cur.get("robot_boot_id")):
                return dict(available=False)
            age = frame["age_s"] + max(0., time.monotonic()-self.display_received)
            if not math.isfinite(age) or age < 0 or age > 1.5:
                return dict(available=False)
            return dict(available=True, packet=packet, age_s=age)

    def poll(self):
        # One read-only stream: full control evidence keeps its 5 Hz cadence;
        # intermediate lightweight reads update only the display cache.
        next_status = 0.
        last_session = None
        fast_display = False
        # Telemetry must never own or delay the browser's motion lease.
        while not self.r.shutdown.is_set():
            cur = None
            started = time.monotonic()
            failed = False
            try:
                with self.lock:
                    cur = dict(self.current) if self.current else None
                if not cur or not cur.get("active"):
                    if self.telemetry is not None:self.telemetry.close()
                    self.r.shutdown.wait(1)
                    continue
                # Calculate source age on Go2; its wall clock may differ by hours.
                # fstat uses the same opened file even if the writer replaces it.
                code = (
                    "import json,os,time;from pathlib import Path;f=(Path("
                    + repr(cur["session"])
                    + ")/'navigation_status.json').open();s=json.load(f);"
                    + "print(json.dumps(dict(snapshot=s,age_s=time.time()-os.fstat(f.fileno()).st_mtime,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())));f.close()"
                )
                if self.telemetry is not None:
                    if self.telemetry.host != self.r.host:
                        self.telemetry.close()
                        self.telemetry.host = self.r.host
                    full = not fast_display or started >= next_status or last_session != cur["id"]
                    if full:
                        next_status = started + .2
                        last_session = cur["id"]
                    result = self.telemetry.read(cur["session"], display_only=not full)
                    received = time.monotonic()
                    with self.lock:
                        if self.current and self.current.get("active") and self.current["id"] == cur["id"]:
                            display = result.get("display")
                            if display:
                                display = dict(display, age_s=display["age_s"]+max(0., received-started))
                            self.display_frame = display
                            self.display_received = received
                            fast_display = bool(display and 0 <= display["age_s"] <= 1.5)
                    if not full:
                        self.r.shutdown.wait(poll_delay(started, time.monotonic(), interval=.1))
                        continue
                else:
                    result = json.loads(self.r.python(code))
                snap = result["snapshot"]
                if snap.get("session_id") != cur["id"]:
                    raise ValueError("Telemetry session identity mismatch")
                received = time.monotonic()
                observe_boot = getattr(self.r, "observe_boot", None)
                if observe_boot and result.get("boot_id"):
                    observe_boot(result["boot_id"], observed_since=started)
                source_age = result.get("age_s")
                age = None
                if (type(source_age) in (int, float) and math.isfinite(source_age)
                        and source_age >= -0.1):
                    # Include the full SSH round trip conservatively.
                    age = max(0.0, source_age) + max(0.0, received - started)
                archive = False
                closed = None
                with self.lock:
                    if (
                        not self.current
                        or self.current["id"] != cur["id"]
                        or not self.current.get("active")
                    ):
                        continue
                    self.snapshot = snap
                    self.snapshot_received = received
                    self.snapshot_age = age
                    self.snapshot_boot_id = result.get("boot_id")
                    if time.monotonic() - self.last_archive >= 1:
                        self.last_archive = time.monotonic()
                        archive = True
                    if snap.get("state") == "closed":
                        self.current["active"] = False
                        closed = dict(self.current)
                # Disk writes cannot block heartbeat HTTP requests on self.lock.
                if archive:
                    atomic(self.snapshot_path, snap)
                    self.audit(
                        "telemetry",
                        state=snap.get("state"),
                        pose=snap.get("pose"),
                        turn=snap.get("turn"),
                        motion_enabled=snap.get("motion_enabled"),
                        alignment={
                            k: v
                            for k, v in (snap.get("alignment") or {}).items()
                            if k != "xy"
                        },
                        message=snap.get("message"),
                        poll_rtt_s=time.monotonic() - started,
                        heartbeat=snap.get("heartbeat"),
                    )
                if closed:
                    atomic(self.current_path, closed)
            except Exception as exc:
                failed = True
                with self.lock:
                    if cur and self.current and self.current["id"] == cur["id"]:
                        self.snapshot["connection_error"] = str(exc)[-300:]
                self.heartbeat_relay.record(
                    "telemetry_error",
                    duration_s=time.monotonic() - started,
                    error=str(exc)[-300:],
                )
            self.r.shutdown.wait(poll_delay(started,time.monotonic(),failed,interval=.1 if fast_display else .2))

    def heartbeat_source(self):
        with self.lock:
            if not self.active() or not self.browser_run:
                return None
            execution = self.snapshot.get('execution') or {}
            if (execution.get('owner') == 'onboard'
                    and execution.get('run_id') == self.browser_run
                    and self.snapshot.get('session_id') == self.current['id']):
                return None  # Local owner needs no redundant SSH lease writes.
            # Patrol renewals depend on fresh browser receipts, not bulky status
            # downloads. Onboard sensor/controller watchdogs remain independent.
            # Guidance retains observation gating for its short-lived guest proof.
            observed_until = 0.0
            if self.guidance_id:
                evidence = self.status()["status_evidence"]
                if (self.browser_view_ok and evidence["freshness"] == "fresh"
                        and self.snapshot_received is not None
                        and isinstance(self.snapshot_age, (int, float))
                        and math.isfinite(self.snapshot_age) and self.snapshot_age >= 0):
                    observed_until = self.snapshot_received + 3.0 - self.snapshot_age
            return dict(
                session=self.current["session"],
                session_id=self.current["id"],
                run_id=self.browser_run,
                received=self.last_browser,
                sequence=self.browser_sequence,
                observed_until=observed_until,
                guidance_id=self.guidance_id, guidance_until=self.guidance_until,
            )

    def heartbeat(self, body):
        received = time.monotonic()
        with self.lock:
            if (
                not self.active()
                or body.get("session_id") != self.current["id"]
                or not self.browser_run
                or body.get("run_id") != self.browser_run
            ):
                raise ApiError(409, "stale_navigation", "导航会话已变化")
            # The reception supervisor owns guided runs. A normal navigation
            # page may observe them, but cannot replace its receipt or proof.
            if self.guidance_id and body.get("guidance_id") != self.guidance_id:
                return dict(ok=True, ignored=True, reason="guidance_owner_required")
            if self.guidance_id and body.get("guidance_id") == self.guidance_id:
                until = body.get("guidance_until", 0.0)
                self.guidance_until = until if type(until) in (int,float) and math.isfinite(until) and 0 < until-received <= OBSERVATION_SECONDS else 0.0
            gap = received - self.last_browser
            self.last_browser = max(self.last_browser, received)
            self.browser_view_ok = body.get("view_fresh") is True
            self.browser_sequence += 1
            sequence = self.browser_sequence
            guidance_remaining_ms = max(0., self.guidance_until-received)*1000 if self.guidance_id else None
        self.heartbeat_relay.wakeup.set()
        client = body.get("client") or {}
        if not isinstance(client, dict):
            client = {}
        # Diagnostic data is informational only; never trust client clocks to renew.
        allowed = (
            "sequence",
            "tick_gap_ms",
            "previous_rtt_ms",
            "previous_error",
            "visibility",
        )
        client = {
            k: v
            for k, v in client.items()
            if k in allowed and isinstance(v, (str, int, float, bool, type(None)))
        }
        client = {k: (v[:160] if isinstance(v, str) else v) for k, v in client.items()}
        self.heartbeat_relay.record(
            "browser_received",
            session_id=body["session_id"],
            run_id=body["run_id"],
            sequence=sequence,
            gap_s=gap,
            handler_ms=(time.monotonic() - received) * 1000,
            view_fresh=body.get("view_fresh") is True,
            guidance_remaining_ms=guidance_remaining_ms,
            client=client,
        )
        return dict(
            ok=True,
            sequence=sequence,
            relay_revision=self.heartbeat_relay.summary["revision"],
        )

    def request(self, kind, payload=None):
        self.audit("request", kind=kind, payload=payload)
        try:
            result = self._request(kind, payload)
            self.audit(
                "response",
                kind=kind,
                ok=True,
                result={k: v for k, v in result.items() if k != "xy"},
            )
            return result
        except Exception as exc:
            self.audit("response", kind=kind, ok=False, error=str(exc))
            raise

    def _request(self, kind, payload=None):
        if not self.active():
            raise ApiError(409, "no_localization", "请先启动地图定位")
        resume_epoch = (payload or {}).get("_stop_epoch", self.stop_epoch)
        if kind in ("start", "stand", "resume"):
            expected = dict(self.current)
            check_motion_mode(self.r, expected_boot=expected.get("robot_boot_id"))
            if not self.active() or self.current["id"] != expected["id"]:
                raise ApiError(409, "stale_navigation", "检查期间定位会话已结束或变化，请重新预览路径")
        if kind == "resume":
            with self.lock:
                if self.stop_epoch != resume_epoch:
                    raise ApiError(409, "navigation_stopped", "已请求停止，禁止继续旧任务")
                payload = self._resume_payload(payload or {})
        rid = uuid.uuid4().hex
        session = self.current["session"]
        session_id = self.current["id"]
        data = dict(payload or {}, id=rid, kind=kind)
        code = (
            "import json,time,os;from pathlib import Path;p=Path("
            + repr(session)
            + ");v="
            + repr(data)
            + ";v['monotonic']=time.monotonic();t=p/'requests'/"
            + repr(rid + ".tmp")
            + ";t.write_text(json.dumps(v));os.replace(t,t.with_suffix('.json'));print('ok')"
        )
        self.r.python(code)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            raw = self.r.python(
                "from pathlib import Path;p=Path("
                + repr(session + "/responses/" + rid + ".json")
                + ");print(p.read_text() if p.exists() else '{}')"
            )
            response = json.loads(raw)
            if response:
                if not response.get("ok"):
                    raise ApiError(
                        409,
                        "navigation_rejected",
                        response.get("error", "导航请求失败"),
                    )
                if kind in ("start", "resume"):
                    with self.lock:
                        if kind == "resume" and (
                            self.stop_epoch != resume_epoch or not self.active()
                            or self.current["id"] != session_id
                            or response["result"].get("run_id") != data.get("run_id")
                        ):
                            raise ApiError(409, "stale_navigation", "任务已停止或变化，禁止恢复心跳")
                        self.browser_run = response["result"]["run_id"]
                        self.last_browser = time.monotonic()
                    response["result"]["session_id"] = session_id
                return response["result"]
            time.sleep(0.15)
        raise ApiError(
            504, "navigation_timeout", "导航响应超时，请查看状态；不要重复启动"
        )

    def plan(self, body):
        if not self.active() or self.current["map_id"] != body.get("map_id"):
            raise ApiError(409, "map_mismatch", "定位地图与航点地图不一致")
        doc = self.r.store.waypoints(body["map_id"])
        if doc["revision"] != body.get("revision"):
            raise ApiError(409, "revision_conflict", "请保存航点并刷新")
        goal = next(
            (p for p in doc["waypoints"] if p["id"] == body.get("waypoint_id")), None
        )
        if not goal:
            raise ApiError(404, "waypoint_missing", "请选中一个已保存的航点")
        return self.request("plan", dict(goal=goal, revision=doc["revision"]))

    def plan_turn(self, body):
        if not self.active() or self.current['map_id'] != body.get('map_id'):
            raise ApiError(409, 'map_mismatch', '请先启动所选地图定位')
        if self.snapshot.get('reception_contract_revision') != 'nav2_reception_v2':
            raise ApiError(409, 'reception_runtime_old', '请重新启动地图定位以加载接待转身接口')
        doc = self.r.store.waypoints(body['map_id'])
        if type(body.get('revision')) is not int or doc['revision'] != body['revision']:
            raise ApiError(409, 'revision_conflict', '航点已变化，请重新保存接待配置')
        return self.request('turn_plan', dict(revision=doc['revision']))

    def plan_patrol(self, body):
        if not self.active() or self.current["map_id"] != body.get("map_id"):
            raise ApiError(409, "map_mismatch", "请先在当前地图启动定位")
        doc = self.r.store.waypoints(body["map_id"])
        if doc["revision"] != body.get("revision"):
            raise ApiError(409, "revision_conflict", "请先保存巡航顺序并刷新")
        ids = doc["route"]["waypoint_ids"]
        points = {p["id"]: p for p in doc["waypoints"]}
        if (
            not 2 <= len(ids) <= 50
            or len(set(ids)) != len(ids)
            or any(i not in points for i in ids)
        ):
            raise ApiError(422, "invalid_route", "请按顺序勾选 2–50 个不同航点并保存")
        return self.request(
            "patrol_plan",
            dict(
                goals=[points[i] for i in ids],
                loop=bool(doc["route"]["loop"]),
                revision=doc["revision"],
            ),
        )

    def move(self, body):
        if not self.active() or body.get("map_id") != self.current["map_id"]:
            raise ApiError(409, "map_mismatch", "地图已变化")
        if body.get("guidance_id") and self.snapshot.get("guidance_contract_revision") != "guest_permit_v1":
            raise ApiError(409, "guidance_runtime_old", "机载导航尚未加载引导监督，请先结束定位后重新启动")
        requires_guest = body.get("guidance_requires_guest", True)
        if type(requires_guest) is not bool:
            raise ApiError(422, "invalid_guidance", "客人监督设置无效")
        if requires_guest is False and (not body.get("guidance_id") or self.snapshot.get("reception_contract_revision") != "nav2_reception_v2"):
            raise ApiError(409, "reception_runtime_old", "请重新启动地图定位以加载接待流程")
        doc = self.r.store.waypoints(self.current["map_id"])
        if doc["revision"] != body.get("revision"):
            raise ApiError(409, "revision_conflict", "航点已变化，请重新规划")
        if type(body.get("icp_apply", True)) is not bool:
            raise ApiError(422, "invalid_icp_setting", "ICP 设置必须为开关值")
        with self.lock:
            if (
                self.starting
                or self.snapshot.get("motion_enabled")
                or self.snapshot.get("state") == "verifying"
            ):
                raise ApiError(409, "navigation_busy", "导航正在运行或检查到点")
            if (
                type(body.get("speed_revision")) is not int
                or body["speed_revision"] != self.settings["revision"]
            ):
                raise ApiError(
                    409, "settings_conflict", "速度设置已变化，请刷新并确认当前速度"
                )
            settings = speed_profile(self.settings)
            self.starting = True
        try:
            from sec_slam2d.nav_guidance import valid_id
            gid = body.get("guidance_id")
            if gid is not None and not valid_id(gid):
                raise ApiError(422, "invalid_guidance", "引导任务编号无效")
            settings = guest_speed_profile(settings, bool(gid) and requires_guest)
            with self.lock:
                self.guidance_id, self.guidance_until = gid, 0.0
            return self.request(
                "start",
                dict(
                    plan_id=body.get("plan_id"),
                    revision=doc["revision"],
                    speeds=settings,
                    icp_apply=False,
                    guidance_id=gid,
                    guidance_requires_guest=requires_guest,
                    onboard_guest=body.get('onboard_guest'),
                ),
            )
        finally:
            with self.lock:
                self.starting = False

    def _resume_payload(self, body):
        value = self.status()
        current = value.get("current") or {}
        recovery = value.get("network_recovery") or {}
        plan = value.get("plan") or {}
        if (not current.get("active") or value["status_evidence"]["freshness"] != "fresh"
                or value.get("telemetry_age_s", 999) > 3
                or value.get("state") != "network_hold"
                or not value.get("motion_enabled") or not recovery.get("active")
                or not recovery.get("manual_required") or recovery.get("kind") != "path"):
            raise ApiError(409, "resume_unavailable", "请等待新鲜机载状态；仅保留中的通信暂停任务可继续")
        expected = dict(session_id=current["id"], map_id=current["map_id"],
                        run_id=value.get("run_id"), pause_id=recovery.get("pause_id"),
                        plan_id=plan.get("id"), revision=plan.get("revision"))
        if any(v is None or body.get(k) != v for k, v in expected.items()):
            raise ApiError(409, "stale_navigation", "任务、地图或暂停编号已变化，请刷新后重新确认")
        if self.r.store.waypoints(current["map_id"])["revision"] != expected["revision"]:
            raise ApiError(409, "revision_conflict", "航点已修改，不能继续旧任务；请停止后重新规划")
        return expected

    def resume(self, body):
        with self.lock:
            if self.starting:
                raise ApiError(409, "navigation_busy", "正在处理导航请求")
            payload = self._resume_payload(body)
            payload["_stop_epoch"] = self.stop_epoch
            self.starting = True
        try:
            return self.request("resume", payload)
        finally:
            with self.lock:
                self.starting = False

    def stop(self, close=False):
        with self.lock:
            self.stop_epoch += 1
            self.last_browser = 0.0
            self.browser_run = None
        if not self.active():
            return dict(stopped=True)
        session = self.current["session"]
        self.r.python(
            "from pathlib import Path;p=Path("
            + repr(session)
            + ");(p/'STOP_NAV').touch();"
            + ("(p/'SHUTDOWN').touch()" if close else "print('STOP_REQUESTED')")
        )
        if close:
            with self.lock:
                self.current["active"] = False
                self.current["ended_reason"] = "close_requested"
                atomic(self.current_path, self.current)
        return dict(stopped=True, localization_closed=close)
