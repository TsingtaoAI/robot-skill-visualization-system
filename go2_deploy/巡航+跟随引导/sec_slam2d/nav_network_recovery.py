"""Bounded browser-link pause; no ROS clients or motor ownership.

Normal path following and the optional waypoint observation may enter. The caller supplies the same sensor/body
checks as active navigation, keeps fresh zero intents, and replans after resume.
Never bypass the independent actuator gate or resurrect a terminated run.
"""
import math
import uuid
from .live_map import atomic
from .nav_checks import read, lease_status
from .localization_guard import tracking_status
from .nav_correction import localization_correction, correction_level

REVISION = "network_replan_continuity_20261027"


class NetworkPause:
    timeout = 120.0
    observation_timeout = 20.0
    stable_seconds = 2.0
    max_pauses = 3

    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.count = 0
        self.run_id = None
        self.kind = "path"
        self.started = None
        self.window_started = None
        self.pause_id = None
        self.manual_required = False
        self.context = None
        self.recovery_settled = None
        self._clear_stability()

    def cancel(self):
        self.active = False
        self.run_id = None
        self.pause_id = None
        self.manual_required = False
        self.context = None
        self.recovery_settled = None
        self._clear_stability()

    def _clear_stability(self):
        self.stable_since = None
        self.pose = None
        self.last_sequence = None
        self.last_scan = None
        self.receipts = 0
        self.scans = 0

    @staticmethod
    def eligible(mission):
        if (mission.run_id and mission.state.get("motion_enabled")
                and mission.state.get("state") == "observing"
                and mission.observation is not None and not mission.observation.done
                and mission.plan and mission.terminal_spin is None
                and mission.arrival is None and not mission.recovery.active):
            return True
        if (mission.run_id and mission.state.get("motion_enabled")
                and mission.state.get("state") in ("obstacle_wait", "replanning", "controller_resume")
                and mission.plan and mission.recovery.active
                and mission.observation is None and mission.terminal_spin is None
                and mission.arrival is None and not mission.correction_review.active
                and mission.localization_pause.started is None):
            return True
        return bool(
            mission.run_id and mission.state.get("motion_enabled")
            and mission.state.get("state") == "moving"
            and mission.plan and mission.handle is not None
            and mission.result is not None and not mission.result.done()
            and mission.observation is None and mission.terminal_spin is None
            and mission.arrival is None and not mission.recovery.active
            and not mission.correction_review.active
            and mission.localization_pause.started is None
        )

    def begin(self, run_id, now, kind="path"):
        if self.count >= self.max_pauses and kind == "observation":
            return {"error": "本次任务通信中断已达3次，保持停车；请检查网络后重新启动"}
        self.count += 1
        self.active = True
        self.run_id = run_id
        self.kind = kind
        self.started = now
        self.window_started = now
        self.pause_id = uuid.uuid4().hex
        self.manual_required = self.count > self.max_pauses
        self._clear_stability()
        return {"waiting": True}

    @property
    def window(self):
        return self.observation_timeout if self.kind == "observation" else self.timeout

    def recheck(self, run_id, pause_id, now):
        # One explicit confirmation opens one new review window. Rotate the
        # nonce so retries or a delayed request cannot authorize another hold.
        if (not self.active or self.kind != "path" or not self.manual_required
                or not run_id or run_id != self.run_id or pause_id != self.pause_id):
            raise ValueError("暂停任务已变化，请刷新后重新确认")
        self.pause_id = uuid.uuid4().hex
        self.manual_required = False
        self.window_started = now
        self._clear_stability()

    def status(self, now):
        return dict(policy=REVISION, active=self.active, kind=self.kind, count=self.count,
                    max_pauses=self.max_pauses, timeout_s=self.window,
                    pause_id=self.pause_id, manual_required=self.manual_required,
                    remaining_s=max(0, math.ceil(self.window-(now-self.window_started)))
                    if self.active and not self.manual_required else 0,
                    elapsed_s=round(max(0.0, now-self.started), 2) if self.started is not None else 0.0,
                    stable_s=round(max(0.0, now-self.stable_since), 2) if self.stable_since is not None else 0.0,
                    fresh_heartbeats=self.receipts, fresh_scans=self.scans)

    def step(self, now, run_id, valid_lease, sequence, scan_stamp, pose, ready):
        if not self.active:
            return {}
        if not run_id or run_id != self.run_id:
            self.cancel()
            return {"error": "导航任务已变化，禁止自动续行"}
        if now-self.window_started >= self.window:
            if self.kind == "observation":
                self.cancel()
                return {"error": "通信恢复或安全复核超过20秒，保持停车；请重新预览路径后启动"}
            self.manual_required = True
        if self.manual_required:
            self._clear_stability()
            return {"waiting": True, "manual_required": True}
        valid_values = (
            type(sequence) is int and sequence > 0
            and isinstance(scan_stamp, (int, float)) and math.isfinite(scan_stamp)
            and pose is not None and len(pose) == 3
            and all(isinstance(v, (int, float)) and math.isfinite(v) for v in pose)
        )
        if not (valid_lease and ready and valid_values):
            self._clear_stability()
            return {"waiting": True}
        changed = self.pose is not None and (
            math.hypot(pose[0]-self.pose[0], pose[1]-self.pose[1]) > .08
            or abs((pose[2]-self.pose[2]+math.pi) % (2*math.pi)-math.pi) > math.radians(5)
        )
        if changed or (self.last_sequence is not None and sequence < self.last_sequence):
            self._clear_stability()
        if self.stable_since is None:
            self.stable_since = now
            self.pose = list(pose)
            self.last_sequence = sequence
            self.last_scan = scan_stamp
        else:
            if sequence > self.last_sequence:
                self.receipts += 1
                self.last_sequence = sequence
            if scan_stamp > self.last_scan:
                self.scans += 1
                self.last_scan = scan_stamp
        if now-self.stable_since >= self.stable_seconds and self.receipts >= 3 and self.scans >= 3:
            self.active = False
            return {"resumed": True}
        return {"waiting": True}


def task_identity(mission):
    plan = mission.plan or {}
    return (mission.root.name, mission.state.get("map_id"), mission.run_id,
            plan.get("id"), plan.get("revision"), dict(plan.get("goal") or {}))


def request_network_resume(mission, request, now):
    """Authorize a fresh review only; never create a run or emit nonzero motion."""
    pause = mission.network_pause
    plan = mission.plan or {}
    if (not mission.state.get("motion_enabled")
            or mission.state.get("state") != "network_hold"
            or request.get("session_id") != mission.root.name
            or request.get("map_id") != mission.state.get("map_id")
            or request.get("plan_id") != plan.get("id")
            or request.get("revision") != plan.get("revision")
            or not plan or pause.context != task_identity(mission)
            or (mission.root / "STOP_NAV").exists()
            or (mission.root / "SHUTDOWN").exists()):
        raise ValueError("任务或地图已变化，禁止继续旧任务")
    pause.recheck(request.get("run_id"), request.get("pause_id"), now)
    mission.state.update(state="network_wait", network_recovery=pause.status(now),
                         message="已请求复核；保持停车，检查通过后重新规划并继续")
    mission.event("network_resume_requested", recovery=pause.status(now))
    return dict(run_id=mission.run_id, pause_id=pause.pause_id, reviewing=True)


def update_network_pause(mission, now, independent_error, heartbeat, recovery_ready, last_pose, stop):
    """Consume a pause tick; return True so other phases cannot emit motion.

    stop is the normal mission transition, including cancellation and gate stop.
    The passed readiness check must include fresh lidar/costmaps and localization.
    """
    pause = mission.network_pause
    if (not pause.active and not heartbeat["valid"]
            and not independent_error and NetworkPause.eligible(mission)):
        # Stop physical motion before asking Nav2 to cancel. Keep the
        # run armed only for this bounded pause, never send stale cmd_vel.
        atomic(mission.drive_path, dict(kind="move", monotonic=now,
               run_id=mission.run_id, velocity=[0.0, 0.0, 0.0]))
        kind = "observation" if mission.observation is not None else "path"
        outcome = pause.begin(mission.run_id, now, kind)
        if outcome.get("error"):
            stop(outcome["error"], "error")
        else:
            pause.context = task_identity(mission)
            if kind == "observation":
                mission.observation.pause_for_link(now)
                mission.state["inspection"] = mission.observation.status()
            else:
                if mission.recovery.active:
                    pause.recovery_settled = mission.recovery.suspend_for_link(now)
                    mission.state["recovery"] = mission.recovery.status(now)
                if mission.result is not None:
                    mission.arrival_result = mission.result
                if mission.handle is not None:
                    mission.handle.cancel_goal_async()
                mission.handle = None
                mission.result = None
            mission.last_cmd = None
            mission.last_cmd_time = 0.0
            mission.event("network_pause_started", heartbeat=heartbeat,
                          goal=mission.plan["goal"], count=pause.count, pause_kind=pause.kind)
    if pause.active:
        atomic(mission.drive_path, dict(kind="move", monotonic=now,
               run_id=mission.run_id, velocity=[0.0, 0.0, 0.0]))
        mission.last_cmd = None
        mission.last_cmd_time = 0.0
        lease = read(mission.root / "lease.json")
        tracking = tracking_status(mission.local)
        sport = mission.body.get("sport") or {}
        velocity = sport.get("velocity", [9.0, 9.0])
        settled = (len(velocity) >= 2 and math.hypot(*velocity[:2]) <= .05
                   and abs(sport.get("yaw_speed", 9.0)) <= .08)
        old_action_ended = ((mission.arrival_result is None or mission.arrival_result.done())
                            and (pause.recovery_settled is None or pause.recovery_settled()))
        if pause.context != task_identity(mission):
            independent_error = "暂停任务或地图已变化，禁止继续旧任务"
        if not independent_error and last_pose:
            correction = localization_correction(last_pose, mission.local)
            if correction_level(correction) == "hard":
                independent_error = "通信暂停期间定位大幅跳变，保持停车；请重新定位"
        if not independent_error and pause.kind == "observation":
            if mission.observation is None:
                independent_error = "环视任务已变化，禁止自动恢复"
            elif now-mission.observation.started > 150:
                independent_error = "环视任务超过150秒，已停止本次巡航"
            else:
                independent_error = mission.observation.check_pause_pose(mission.local)
        if independent_error:
            stop(independent_error, "error")
        else:
            was_manual = pause.manual_required
            outcome = pause.step(
                now, mission.run_id, lease_status(lease, mission.run_id)["valid"],
                lease.get("browser_sequence"), mission.local.get("source_stamp"),
                mission.local.get("map_pose"),
                recovery_ready and tracking["ready"] and tracking["mode"] == "normal"
                and settled and old_action_ended,
            )
            mission.state["network_recovery"] = pause.status(now)
            mission.state["tracking"] = tracking
            if pause.manual_required and not was_manual:
                mission.event("network_task_held", recovery=pause.status(now))
            if outcome.get("error"):
                stop(outcome["error"], "error")
            elif outcome.get("resumed"):
                if pause.kind == "observation":
                    mission.observation.resume_after_link(now)
                    mission.state.update(state="observing", inspection=mission.observation.status(),
                                         message="通信与定位已稳定，继续本次环视")
                    mission.event("observation_link_recovered", recovery=pause.status(now))
                    return True  # This tick still writes only zero; next tick rechecks rotation safety.
                mission.motion_progress.reset()
                mission.passage.reset()
                mission.recovery_kind = "network"
                outcome = mission.recovery.begin(
                    "通信已恢复，重新验证通往原目标的路径", now,
                    mission.local.get("obstacle_scan", {}).get("wall_time", 0),
                )
                if outcome.get("error"):
                    stop(outcome["error"], "error")
                else:
                    mission.state.update(state="controller_resume",
                        message="通信已稳定，正在重新规划；通过检查后继续原任务")
                    mission.event("network_link_recovered", recovery=pause.status(now))
            else:
                if pause.manual_required:
                    mission.state.update(state="network_hold",
                        message="自动复核窗口或次数已达上限，任务已保留；保持停车，确认现场后点击复核并继续，或停止取消任务")
                else:
                    remaining = pause.status(now)["remaining_s"]
                    mission.state.update(state="network_wait",
                        message=("通信中断已暂停，等待连接和定位稳定后"
                                 + ("继续环视" if pause.kind == "observation" else "自动重新规划")
                                 + "（剩余%d秒）；可点击停止取消续行") % remaining)
        return True
    return False
