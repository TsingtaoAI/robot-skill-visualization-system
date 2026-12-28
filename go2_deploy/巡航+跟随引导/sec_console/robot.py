"""Explicit SSH adapter for the already-tested SEC mapping service only."""

from sec_common.lifecycle import WorkerGroup
from sec_clock.client import ClockSync
from .motion_preflight import check_motion_mode

from .transport import SshTransport, python_command
import base64, hashlib, json, shlex, subprocess, threading, time, uuid
from pathlib import Path, PurePosixPath
from .storage import ApiError, atomic
from .resume import validate_resume, validate_initial_pose
from .navigation import Navigation
from .status_evidence import navigation_evidence, session_matches
from sec_common.telemetry import finite_age

ACTIVE_PHASES = (
    "starting",
    "mapping",
    "stopping",
    "saving",
    "localizing",
    "awaiting_confirmation",
    "resuming",
)

BOOT_PROBE = "from pathlib import Path;import json;print(json.dumps(dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())))"


class Robot:
    def __init__(self, config, store, base, *, autostart=True):
        self.config = config
        self.store = store
        self.base = Path(base)
        self.remote = config["robot"]["remote_root"].rstrip("/")
        self.host = config["robot"]["ssh_host"]
        if (
            not self.remote.startswith("/")
            or "nav_thesis_sec" not in PurePosixPath(self.remote).parts
            or ".." in PurePosixPath(self.remote).parts
        ):
            raise ValueError("Robot work must stay under nav_thesis_sec")
        self.lock = threading.RLock()
        self.operation = None
        self.snapshot = None
        self.last_snapshot = 0.0
        self.backend_age = 0.0
        self.mapping_boot_id = None
        self.connected = None
        self.connection_error = None
        self.last_connection = 0.0
        self.connection_received = None
        self.robot_boot_id = None
        self.boot_observed_since = -1.0
        self.shutdown = threading.Event()
        self.current_path = store.root / "current_scan.json"
        self.current = (
            json.loads(self.current_path.read_text())
            if self.current_path.exists()
            else None
        )
        if self.current and not session_matches(self.current, self.remote):
            self.current = dict(self.current, phase="stopped_without_map", ended_reason="source_mismatch")
        self.ssh_control_dir = store.root / "ssh_mux"
        self.ssh_control_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.ssh_control_dir.chmod(0o700)
        self.transport = SshTransport(self.host, self.ssh_control_dir)
        self.navigation = Navigation(self, autostart=False)
        self.clock_sync = ClockSync(self)
        self._workers = WorkerGroup(self.shutdown, [
            ("sec-mapping-poll", self.poll), ("sec-clock-sync", self.clock_sync.run)
        ])
        if autostart:
            self.start_workers()

    def start_workers(self):
        self.navigation.start_workers()
        self._workers.start()

    def close(self, timeout=3.0):
        deadline = time.monotonic() + max(0.0, timeout)
        pending = self._workers.close(timeout)
        return pending + self.navigation.close(max(0.0, deadline - time.monotonic()))

    def ssh(self, command, timeout=10):
        return self.transport.run(command, timeout)

    def python(self, code, timeout=10):
        return self.ssh(python_command(code), timeout)

    def put(self, path, data):
        return self.transport.put(path, data)

    def env(self):
        return (
            "source /opt/ros/foxy/setup.bash; unset CYCLONEDDS_URI; export ROS_DOMAIN_ID=164 ROS_LOCALHOST_ONLY=1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; cd "
            + shlex.quote(self.remote)
            + "; "
        )

    def status(self):
        with self.lock:
            snap = {
                k: v
                for k, v in (self.snapshot or {}).items()
                if k not in ("scan", "map", "feed")
            }
            age = time.monotonic() - self.last_snapshot if self.last_snapshot else None
            nav = self.navigation.status()
            mapping_age = age + self.backend_age if finite_age(age) and finite_age(self.backend_age) else None
            mapping_evidence = navigation_evidence(
                self.current,
                dict(snap, session_id=(self.current or {}).get("id")
                     if snap.get("session") == (self.current or {}).get("session") else None),
                mapping_age, self.last_snapshot or None, self.mapping_boot_id, self.remote,
            )
            connection_age = (time.monotonic() - self.connection_received
                              if self.connection_received is not None else None)
            return dict(
                connected=self.connected if connection_age is not None and connection_age <= 20 else None,
                connection_age_s=connection_age,
                robot_boot_id=self.robot_boot_id,
                connection_error=self.connection_error,
                connection_checked_at=self.last_connection,
                current=self.current,
                operation=self.operation,
                snapshot=snap,
                snapshot_age_s=age,
                backend_age_s=self.backend_age,
                mapping_status_evidence=mapping_evidence,
                localization=dict(available=True, state=nav.get("state", "idle")),
                navigation=nav,
                clock_sync=self.clock_sync.status(),
            )

    def poll(self):
        while not self.shutdown.is_set():
            cycle_started = time.monotonic()
            poll_period = 1.0
            try:
                with self.lock:
                    current = dict(self.current) if self.current else None
                if current and current.get("phase") in ACTIVE_PHASES:
                    poll_period = 0.2
                    with self.lock:
                        known = (
                            (self.snapshot or {}).get("map_updates", -1)
                            if (self.snapshot or {}).get("map")
                            else -1
                        )
                    session = current["session"]
                    code = (
                        "import json,time;from pathlib import Path;p=Path("
                        + repr(session + "/live.json")
                        + ");s=json.loads(p.read_text());\nif s.get('map_updates')=="
                        + repr(known)
                        + ":s.pop('map',None)\nprint(json.dumps(dict(snapshot=s,age=time.time()-p.stat().st_mtime,boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())))"
                    )
                    result = json.loads(self.python(code))
                    self.observe_boot(result.get("boot_id"), observed_since=cycle_started)
                    snap = result["snapshot"]
                    with self.lock:
                        if (
                            self.current
                            and self.current["id"] == current["id"]
                            and self.current["phase"] in ACTIVE_PHASES
                        ):
                            if "map" not in snap and self.snapshot:
                                snap["map"] = self.snapshot.get("map")
                            self.snapshot = snap
                            self.last_snapshot = time.monotonic()
                            self.backend_age = (result["age"] + max(0, self.last_snapshot - cycle_started)
                                                if finite_age(result.get("age")) else None)
                            self.mapping_boot_id = result.get("boot_id")
                            if self.current["phase"] not in (
                                "stopping",
                                "saving",
                            ) and snap.get("state") in (
                                "running",
                                "localizing",
                                "awaiting_confirmation",
                                "resuming",
                            ):
                                phase = (
                                    "mapping"
                                    if snap["state"] == "running"
                                    else snap["state"]
                                )
                                if self.current["phase"] != phase:
                                    self.current["phase"] = phase
                                    atomic(self.current_path, self.current)
                            if snap.get("state") == "stopped" and self.current[
                                "phase"
                            ] not in ("stopping", "saving"):
                                self.current["phase"] = "stopped"
                                atomic(self.current_path, self.current)
                elif time.time() - self.last_connection > 15:
                    result = json.loads(self.python(BOOT_PROBE))
                    self.observe_boot(result.get("boot_id"), observed_since=cycle_started)
                else:
                    self.shutdown.wait(1)
                    continue
                with self.lock:
                    self.connected = True
                    self.connection_error = None
                    self.last_connection = time.time()
                    self.connection_received = time.monotonic()
            except Exception as exc:
                poll_period = 1.0
                with self.lock:
                    self.connected = False
                    self.connection_error = str(exc)[-300:]
                    self.last_connection = time.time()
                    self.connection_received = time.monotonic()
            self.shutdown.wait(
                max(0.02, poll_period - (time.monotonic() - cycle_started))
            )

    def observe_boot(self, boot_id, *, observed_since=None):
        """Invalidate only sessions with proof they belong to an earlier boot."""
        with self.lock:
            if not isinstance(boot_id, str) or not boot_id.strip():
                return
            stamp = time.monotonic() if observed_since is None else observed_since
            if stamp < self.boot_observed_since:
                return
            self.robot_boot_id = boot_id
            self.boot_observed_since = stamp
            nav = self.navigation
            with nav.lock:
                cur = nav.current
                if cur and cur.get("robot_boot_id") and cur["robot_boot_id"] != boot_id and cur.get("ended_reason") != "robot_rebooted":
                    cur.update(active=False, ended_reason="robot_rebooted")
                    nav.snapshot_received = nav.snapshot_age = None
                    nav.snapshot_boot_id = None
                    nav.last_browser = 0.0
                    nav.browser_run = None
                    atomic(nav.current_path, cur)
            cur = self.current
            if cur and cur.get("phase") in ACTIVE_PHASES and cur.get("robot_boot_id") and cur["robot_boot_id"] != boot_id:
                cur.update(phase="stopped", ended_reason="robot_rebooted")
                self.snapshot = None
                self.last_snapshot = 0
                atomic(self.current_path, cur)

    def begin(self, kind, fn):
        with self.lock:
            if self.clock_sync.synchronizing and kind not in ("start_localization", "start_scan", "resume_scan"):
                raise ApiError(409, "clock_sync_busy", "正在进行开机校时，请稍后重试")
            if self.operation and self.operation["state"] == "running":
                raise ApiError(409, "operation_busy", "另一个操作正在进行，请等待完成")
            op = dict(
                id=uuid.uuid4().hex,
                kind=kind,
                state="running",
                message="正在连接机器狗",
                started_at=time.time(),
            )
            self.operation = op

        def worker():
            try:
                if kind in ("start_localization", "start_scan", "resume_scan"):
                    with self.lock:
                        op["message"] = "正在检查局域网时钟和运动服务"
                    with self.clock_sync.startup(op) as boot_id:
                        state = check_motion_mode(self, expected_boot=boot_id)
                        op["robot_boot_id"] = state["boot_id"]
                        self.observe_boot(state["boot_id"])
                        value = fn()
                else:
                    value = fn()
                with self.lock:
                    op.update(
                        state="succeeded",
                        message="操作完成",
                        result=value,
                        finished_at=time.time(),
                    )
            except Exception as exc:
                with self.lock:
                    op.update(
                        state="failed", message=str(exc)[-800:], finished_at=time.time()
                    )
                    if (
                        kind in ("start_scan", "resume_scan")
                        and self.current
                        and self.current["phase"] == "starting"
                        and not self.current.get("launch_attempted")
                    ):
                        self.current["phase"] = "stopped_without_map"
                        atomic(self.current_path, self.current)
            atomic(self.store.root / "operations" / (op["id"] + ".json"), op)

        threading.Thread(target=worker, daemon=True).start()
        return dict(op)

    def resume(self, body):
        request = validate_resume(self.store, body)
        return self.start(request["name"], request)

    def start(self, name, resume_request=None):
        if not isinstance(name, str) or not name.strip() or len(name) > 80:
            raise ApiError(422, "invalid_name", "请输入 1–80 个字符的地图名称")
        with self.lock:
            if self.navigation.active():
                raise ApiError(409, "navigation_active", "请先结束导航定位，再启动扫图")
            if self.current and self.current["phase"] in ACTIVE_PHASES:
                raise ApiError(409, "scan_active", "已有扫图任务，请先停止并保存")

        def work():
            # The robot-side lock also protects against legacy browser sessions.
            self.python(
                "from pathlib import Path;import fcntl;p=Path("
                + repr(self.remote + "/live_sessions")
                + ");p.mkdir(exist_ok=True);f=open(p/'live.lock','a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)"
            )
            sid = (
                "s_"
                + time.strftime("%Y%m%d_%H%M%S", time.gmtime())
                + "_"
                + uuid.uuid4().hex[:6]
            )
            session = self.remote + "/live_sessions/" + sid
            self.put(
                session + "/upstream_slam.yaml",
                (self.base / "mapping_parameters.yaml").read_bytes(),
            )
            cur = dict(
                id=sid,
                session=session,
                name=name.strip(),
                robot_boot_id=self.operation.get("robot_boot_id"),
                phase="starting",
                started_at=time.time(),
            )
            if resume_request:
                cur["parent_map_id"] = resume_request["parent_map_id"]
            with self.lock:
                self.current = cur
                self.snapshot = None
                self.last_snapshot = 0
                atomic(self.current_path, cur)
            if resume_request:
                with self.store.lock:
                    parent = self.store.path(resume_request["parent_map_id"])
                    files = {
                        name: (parent / name).read_bytes()
                        for name in (
                            "slam_graph.data",
                            "slam_graph.posegraph",
                            "occupancy_grid.json",
                        )
                    }
                import hashlib

                hashes = {
                    name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()
                }
                for file_name, raw in files.items():
                    self.put(session + "/parent_map/" + file_name, raw)
                check = (
                    "from pathlib import Path;import hashlib;p=Path("
                    + repr(session + "/parent_map")
                    + ");expected="
                    + repr(hashes)
                    + ";assert all(hashlib.sha256((p/k).read_bytes()).hexdigest()==v for k,v in expected.items()),'Transferred graph checksum mismatch'"
                )
                self.python(check)
                self.put(session + "/resume.json", json.dumps(resume_request).encode())
            launch = (
                "import subprocess,os;from pathlib import Path;p=Path("
                + repr(session)
                + ");log=open(p/'launcher.log','wb');proc=subprocess.Popen(['python3','-B','-m','sec_slam2d.live_map','--session',str(p),'--duration','1200'],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);(p/'console_launch.pid').write_text(str(proc.pid));print(proc.pid)"
            )
            with self.lock:
                self.current["launch_attempted"] = True
                atomic(self.current_path, self.current)
            self.ssh(self.env() + "python3 -B -c " + shlex.quote(launch))
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline:
                try:
                    snap = json.loads(
                        self.python(
                            "import json;from pathlib import Path;print((Path("
                            + repr(session)
                            + ")/'live.json').read_text())"
                        )
                    )
                    if snap.get("state") == "stopped":
                        raise RuntimeError(snap.get("error", "扫图进程已退出"))
                    if snap.get("state") in (
                        "running",
                        "localizing",
                        "awaiting_confirmation",
                    ):
                        return dict(
                            session_id=sid,
                            message=(
                                "已进入续扫定位检查，请保持站定"
                                if resume_request
                                else "实时扫图已启动"
                            ),
                        )
                except RuntimeError as exc:
                    if "No such file" not in str(exc):
                        raise
                time.sleep(0.5)
            raise RuntimeError(
                "启动尚未确认，请查看状态。可使用停止并保存结束该任务；不要重复启动。"
            )

        return self.begin("resume_scan" if resume_request else "start_scan", work)

    def relocalize_resume(self, body):
        with self.lock:
            if (
                not self.current
                or self.current["id"] != body.get("session_id")
                or self.current["phase"] not in ("localizing", "awaiting_confirmation")
            ):
                raise ApiError(
                    409, "resume_not_localizing", "仅在续扫定位检查阶段可以重新选择位置"
                )
            current = dict(self.current)
            generation = (self.snapshot or {}).get("resume", {}).get("generation")
            if not generation or body.get("generation") != generation:
                raise ApiError(
                    409, "stale_localization", "定位轮次已改变，请刷新后重试"
                )
        pose = validate_initial_pose(
            self.store, current["parent_map_id"], body.get("initial_pose")
        )
        next_generation = uuid.uuid4().hex

        def work():
            session = current["session"]
            request = dict(
                session_id=current["id"],
                generation=generation,
                next_generation=next_generation,
                initial_pose=pose,
            )
            code = (
                "import json,time;from pathlib import Path;p=Path("
                + repr(session)
                + ");s=json.loads((p/'live.json').read_text());assert time.time()-(p/'live.json').stat().st_mtime<3 and s['state'] in ('localizing','awaiting_confirmation') and not s['resume']['confirmed'] and s['resume']['generation']=="
                + repr(generation)
                + ",'Continuation state changed';v="
                + repr(request)
                + ";v['created_at']=time.time();t=p/'RELOCALIZE_RESUME.tmp';t.write_text(json.dumps(v));t.replace(p/'RELOCALIZE_RESUME.json')"
            )
            self.python(code)
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                snap = json.loads(
                    self.python(
                        "from pathlib import Path;print((Path("
                        + repr(session)
                        + ")/'live.json').read_text())"
                    )
                )
                if snap.get("resume", {}).get("generation") == next_generation:
                    return dict(
                        session_id=current["id"],
                        message="已重新指定粗略位置，AMCL 正在自动修正",
                    )
                if snap.get("state") == "stopped" or snap.get("resume", {}).get(
                    "relocalization_error"
                ):
                    raise RuntimeError(
                        snap.get("error")
                        or snap["resume"].get("relocalization_error", "采集已停止")
                    )
                time.sleep(0.2)
            raise RuntimeError("重定位请求尚未确认，请查看状态")

        return self.begin("relocalize_resume", work)

    def confirm_resume(self, session_id, generation=None):
        with self.lock:
            if (
                not self.current
                or self.current["id"] != session_id
                or self.current["phase"] != "awaiting_confirmation"
            ):
                raise ApiError(
                    409, "alignment_not_ready", "当前续扫定位尚未就绪，请检查地图对齐"
                )
            current = dict(self.current)
            if generation != (self.snapshot or {}).get("resume", {}).get("generation"):
                raise ApiError(
                    409, "stale_localization", "定位轮次已改变，请重新核对墙线"
                )

        def work():
            session = current["session"]
            code = (
                "import json,time;from pathlib import Path;p=Path("
                + repr(session)
                + ");s=json.loads((p/'live.json').read_text());assert time.time()-(p/'live.json').stat().st_mtime<3 and s['state']=='awaiting_confirmation' and s['cloud_age_s']<1.5 and s['resume']['alignment']['ready'] and s['resume'].get('generation')=="
                + repr(generation)
                + ",'Alignment stale or not ready';v=dict(session_id=p.name,created_at=time.time(),generation=s['resume'].get('generation'));t=p/'CONFIRM_RESUME.tmp';t.write_text(json.dumps(v));t.replace(p/'CONFIRM_RESUME.json')"
            )
            self.python(code)
            deadline = time.monotonic() + 18
            while time.monotonic() < deadline:
                snap = json.loads(
                    self.python(
                        "from pathlib import Path;print((Path("
                        + repr(session)
                        + ")/'live.json').read_text())"
                    )
                )
                if snap.get("state") == "running" and snap.get("resume", {}).get(
                    "confirmed"
                ):
                    return dict(
                        session_id=session_id,
                        message="定位已确认，正在原地图基础上续扫",
                    )
                if snap.get("state") == "stopped":
                    raise RuntimeError(snap.get("error", "续扫已停止"))
                if snap.get("resume", {}).get("confirmation_error"):
                    raise RuntimeError(snap["resume"]["confirmation_error"])
                time.sleep(0.3)
            raise RuntimeError("续扫切换尚未确认，请查看状态或停止采集")

        return self.begin("confirm_resume", work)

    def stop_save(self):
        with self.lock:
            if not self.current or self.current["phase"] == "saved":
                raise ApiError(409, "no_active_scan", "当前没有需要保存的扫图任务")
            current = dict(self.current)

        def work():
            with self.lock:
                self.current["phase"] = "stopping"
                atomic(self.current_path, self.current)
            session = current["session"]
            cmd = (
                self.env()
                + "python3 -B -m sec_slam2d.save_live_session --session "
                + shlex.quote(session)
            )
            try:
                self.ssh(cmd, timeout=45)
            except RuntimeError:
                snap = json.loads(
                    self.python(
                        "from pathlib import Path;print((Path("
                        + repr(session)
                        + ")/'live.json').read_text())"
                    )
                )
                if snap.get("state") == "stopped" and (
                    not snap.get("map")
                    or (snap.get("resume") and not snap["resume"].get("confirmed"))
                ):
                    with self.lock:
                        self.current["phase"] = "stopped_without_map"
                        self.snapshot = snap
                        atomic(self.current_path, self.current)
                    return dict(
                        message="采集已停止，未保存未确认的地图；原图保持不变。"
                    )
                raise
            final_snapshot = json.loads(
                self.python(
                    "from pathlib import Path;print((Path("
                    + repr(session)
                    + ")/'live.json').read_text())"
                )
            )
            with self.lock:
                self.snapshot = final_snapshot
                self.last_snapshot = time.monotonic()
                self.backend_age = 0.0
                self.current["phase"] = "saving"
                atomic(self.current_path, self.current)
                self.operation["message"] = "采集已停止，正在归档地图"
            temp = self.store.root / "imports" / current["id"]
            temp.mkdir(parents=True, exist_ok=True)
            # Copy a fixed allowlist, never arbitrary paths from HTTP input.
            for name in [
                "map.pgm",
                "map.yaml",
                "occupancy_grid.json",
                "save_report.json",
                "slam_graph.data",
                "slam_graph.posegraph",
            ]:
                source = session + "/saved_map/" + name
                try:
                    raw = self.ssh("cat " + shlex.quote(source), timeout=30)
                except RuntimeError:
                    if name.startswith("slam_graph"):
                        continue
                    raise
                (temp / name).write_bytes(raw)
            result = self.store.import_saved(temp, current["id"], current["name"])
            with self.lock:
                self.current.update(phase="saved", map_id=result["id"])
                atomic(self.current_path, self.current)
            return dict(
                map_id=result["id"],
                message="地图已保存到工作站；原始录包保留在机器狗 SEC 中",
            )

        return self.begin("stop_save_scan", work)
