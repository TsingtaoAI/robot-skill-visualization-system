"""Existing mission transitions, preserving stop/cancel/zero-command order.

Only the coordinator invokes these functions. They do not run a second control
loop. Nav2 futures stay in MissionContext so a transition cannot silently own
a different action handle. All velocity intents still pass through nav_gate.
"""

import math
import time
from .live_map import atomic
from .nav_arrival import ArrivalCheck
from .nav_config import ARRIVAL_SETTLED_XY_TOLERANCE
from .nav_goal_policy import observation_key
from .nav_heading import TerminalSpin, path_heading

try:
    from .nav_inspection import Observation
except ImportError:
    Observation = None


def stop(mission, message, phase="stopped"):
    atomic(mission.drive_path, dict(kind="stop", monotonic=time.monotonic()))
    if mission.terminal_spin is not None:
        mission.state["terminal_heading"] = dict(
            mission.terminal_spin.status(time.monotonic()), cancelled=True
        )
        mission.terminal_spin.cancel()
        mission.terminal_spin = None
    if mission.observation:
        mission.state["inspection"] = dict(
            mission.observation.status(), phase="cancelled", error=message
        )
        mission.observation = None
    if mission.network_pause is not None:
        mission.network_pause.cancel()
        mission.state["network_recovery"] = mission.network_pause.status(time.monotonic())
    mission.cancel_preview()
    if mission.patrol:
        mission.patrol.active = False
        mission.state["patrol"] = dict(
            mission.patrol.status(), phase=phase, message=message
        )
        mission.patrol = None
    if mission.recovery:
        mission.state["recovery"] = mission.recovery.status(time.monotonic())
        mission.recovery.cancel()
        mission.state["recovery"]["active"] = False
    if mission.state.get("plan"):
        mission.state["last_path"] = mission.state["plan"]["xy"]
    if mission.run_id:
        detail = {
            k: v
            for k, v in (mission.local.get("localization") or {}).items()
            if k != "candidates"
        }
        alignment = {
            k: v
            for k, v in (
                (mission.local.get("resume") or {}).get("alignment") or {}
            ).items()
            if k != "xy"
        }
        mission.state["last_stop"] = dict(
            wall_time=time.time(),
            run_id=mission.run_id,
            message=message,
            goal=mission.plan["goal"] if mission.plan else None,
            map_pose=mission.local.get("map_pose"),
            localization=detail,
            alignment=alignment,
            progress=mission.state.get("progress"),
        )
        mission.event(
            "stop",
            **mission.state["last_stop"],
            odom_pose=mission.local.get("pose"),
            correction=mission.state.get("localization_correction"),
            body=mission.body.get("sport")
        )
    mission.localization_pause.reset()
    mission.guest_pause=None
    mission.tracking_monitor.reset()
    mission.state.pop("localization_pause", None)
    mission.state.pop("tracking", None)
    mission.state.pop("goal_heading_active", None)
    mission.motion_progress.reset()
    mission.endpoint_review.reset()
    mission.correction_review.reset()
    (mission.root / "RELOCALIZE_NAV.json").unlink(missing_ok=True)
    mission.correction_result = None
    mission.correction_barrier = None
    if mission.handle:
        mission.handle.cancel_goal_async()
    mission.handle = None
    mission.result = None
    mission.run_id = None
    mission.state.pop('execution', None)
    mission.last_cmd = None
    mission.plan = None
    mission.arrival = None
    mission.arrival_result = None
    mission.state.update(state=phase, motion_enabled=False, message=message, plan=None)


def native_goal_reached(mission):
    """Consume FollowPath SUCCEEDED once; do not run a second goal checker.

    Paths are expressed in sec_live_map and Nav2's stateful goal checker owns
    this result. Standalone Spin still needs a stopped heading confirmation.
    """
    mission.event('native_goal_accepted', goal=mission.plan['goal'],
                  map_pose=mission.local.get('map_pose'), owner='Nav2 SimpleGoalChecker')
    if (mission.inspection_config and observation_key(mission.run_id,
            mission.plan['goal'], mission.patrol) not in mission.observed_goals):
        start_observation(mission)
    elif mission.patrol:
        next_patrol_leg(mission, 'nav2_goal_checker_succeeded')
    else:
        stop(mission, '已到达 ' + mission.plan['goal']['name'], 'arrived')


def begin_arrival(mission, reason, position_gate=None):
    atomic(
        mission.drive_path,
        dict(
            kind="move",
            monotonic=time.monotonic(),
            run_id=mission.run_id,
            velocity=[0.0, 0.0, 0.0],
        ),
    )
    mission.arrival_result = mission.result
    if mission.handle:
        mission.handle.cancel_goal_async()
    mission.handle = None
    mission.result = None
    mission.last_cmd = None
    mission.arrival = ArrivalCheck(
        mission.plan["goal"], mission.local, mission.position_latched, position_gate=position_gate
    )
    mission.state.update(
        state="verifying",
        motion_enabled=True,
        message="正在停稳复核朝向；小幅波动允许容错，持续超差才补转",
    )
    mission.event(
        "arrival_verification_started",
        reason=reason,
        map_pose=mission.local.get("map_pose"),
        source_stamp=mission.local.get("source_stamp"),
    )


def start_heading(mission, reason):
    # Keep the same XY evidence through the one permitted heading retry.
    position_gate = getattr(mission.arrival, "position_gate", None)
    atomic(
        mission.drive_path,
        dict(
            kind="move",
            monotonic=time.monotonic(),
            run_id=mission.run_id,
            velocity=[0.0, 0.0, 0.0],
        ),
    )
    old_result = (
        mission.result if mission.result is not None else mission.arrival_result
    )
    if mission.handle:
        mission.handle.cancel_goal_async()
    mission.handle = None
    mission.result = None
    mission.last_cmd = None
    mission.last_cmd_time = 0.0
    mission.arrival = None
    mission.recovery.reset()
    mission.motion_progress.reset()
    mission.endpoint_review.used = True
    mission.position_latched = True
    mission.terminal_spin = TerminalSpin(
        mission.plan["goal"],
        mission.local,
        mission.send_spin,
        old_result,
        time.monotonic(),
        mission.speeds["angular_rps"],
        position_gate=position_gate,
        localization_timeout=None,
    )
    mission.state.update(
        state="aligning",
        goal_heading_active=True,
        message="位置已到达，停稳后由 Nav2 Spin 调整最终朝向",
    )
    mission.event(
        "terminal_spin_started",
        reason=reason,
        goal=mission.plan["goal"],
        map_pose=mission.local.get("map_pose"),
        attempt=mission.terminal_retries,
    )


def start_path_heading(mission, prepared, now):
    """Same Spin owner and motion gate, before submitting the new FollowPath."""
    yaw=path_heading(prepared,mission.local,mission.plan['goal'])
    if yaw is None:return False
    atomic(mission.drive_path,dict(kind='move',monotonic=now,
           run_id=mission.run_id,velocity=[0.,0.,0.]))
    old_result=mission.result if mission.result is not None else mission.arrival_result
    if mission.handle:mission.handle.cancel_goal_async()
    mission.handle=None;mission.result=None;mission.last_cmd=None;mission.last_cmd_time=0.
    pose=mission.local['map_pose']
    mission.terminal_spin=TerminalSpin(dict(x=pose[0],y=pose[1],yaw=yaw),
        mission.local,mission.send_spin,old_result,now,mission.speeds['angular_rps'],path_start=True,localization_timeout=None)
    mission.terminal_spin.review.request_relocalization=mission.correction_review.request_relocalization
    mission.terminal_spin.prepared=prepared
    mission.motion_progress.reset()
    mission.state.update(state='aligning',message='新路径转角较大，停稳后先对齐路径方向')
    mission.event('path_spin_started',heading=mission.terminal_spin.status(now),goal=mission.plan['goal'])
    return True


def resume_path_heading(mission, spin, now):
    """A corrected map pose invalidates the path prepared before the turn."""
    mission.arrival_result=None
    mission.last_cmd=None;mission.last_cmd_time=0.
    mission.correction_review.reset()
    if spin.review_count:
        mission.recovery_kind='localization'
        outcome=mission.recovery.begin('起步转向定位已复核，重新规划原目标路径',now,
                                      mission.local.get('obstacle_scan',{}).get('wall_time',0))
        mission.state.update(state='obstacle_wait',message='定位已复核，等待新雷达后重新规划原目标')
        return outcome
    mission.recovery.follow_prepared(spin.prepared,now)
    mission.state.update(state='controller_resume',message='起步方向已复核，正在交回路径跟随')
    return {}


def start_observation(mission):
    mission.observed_goals.add(
        observation_key(mission.run_id, mission.plan["goal"], mission.patrol)
    )
    atomic(
        mission.drive_path,
        dict(
            kind="move",
            monotonic=time.monotonic(),
            run_id=mission.run_id,
            velocity=[0.0, 0.0, 0.0],
        ),
    )
    if mission.handle:
        mission.handle.cancel_goal_async()
    mission.arrival_result = (
        mission.result if mission.result is not None else mission.arrival_result
    )
    mission.handle = None
    mission.result = None
    mission.last_cmd = None
    mission.last_cmd_time = 0.0
    mission.arrival = None
    mission.recovery.reset()
    mission.motion_progress.reset()
    mission.endpoint_review.reset()
    mission.correction_review.reset()
    mission.observation = Observation(
        mission.root,
        mission.run_id,
        mission.plan["goal"],
        mission.local,
        dict(
            mission.inspection_config,
            max_turn_rate=min(0.55, mission.speeds["angular_rps"]),
        ),
        mission.patrol.lap if mission.patrol else 0,
    )
    mission.state.update(
        state="observing",
        message="位置已到达，先停稳环拍；结束后再处理目标朝向",
        inspection=mission.observation.status(),
    )
    mission.event("inspection_started", inspection=mission.observation.status())


def next_patrol_leg(mission, reason):
    atomic(
        mission.drive_path,
        dict(
            kind="move",
            monotonic=time.monotonic(),
            run_id=mission.run_id,
            velocity=[0.0, 0.0, 0.0],
        ),
    )
    if (
        mission.inspection_config
        and observation_key(mission.run_id, mission.plan["goal"], mission.patrol)
        not in mission.observed_goals
    ):
        if (
            math.hypot(
                mission.local["map_pose"][0] - mission.plan["goal"]["x"],
                mission.local["map_pose"][1] - mission.plan["goal"]["y"],
            )
            <= ARRIVAL_SETTLED_XY_TOLERANCE
        ):
            start_observation(mission)
        else:
            stop(mission, "航点观察尚未执行且位置超出范围，请重新预览路径", "error")
        return
    reached = mission.plan["goal"]
    mission.event(
        "patrol_waypoint_reached",
        goal=reached,
        reason=reason,
        map_pose=mission.local.get("map_pose"),
        patrol=mission.patrol.status(),
    )
    if not mission.patrol.advance():
        stop(mission, "巡航完成；最后航点的位置与朝向已确认", "arrived")
        return
    mission.arrival_result = (
        mission.result if mission.result is not None else mission.arrival_result
    )
    if mission.handle:
        mission.handle.cancel_goal_async()
    mission.handle = None
    mission.result = None
    mission.last_cmd = None
    mission.last_cmd_time = 0.0
    mission.arrival = None
    mission.terminal_retries = 0
    mission.arrival_retries = 0
    mission.position_latched = False
    mission.passage.reset()
    mission.endpoint_review.reset()
    mission.motion_progress.reset()
    mission.state.pop("goal_heading_active", None)
    mission.state.pop("terminal_retry", None)
    mission.state.pop("endpoint_review", None)
    mission.plan["goal"] = mission.patrol.goal()
    mission.state["plan"]["goal"] = mission.plan["goal"]
    mission.state["patrol"] = mission.patrol.status()
    mission.recovery.reset()
    mission.recovery_kind = "patrol"
    outcome = mission.recovery.begin(
        "巡航切换到 " + mission.plan["goal"]["name"],
        time.monotonic(),
        mission.local.get("obstacle_scan", {}).get("wall_time", 0),
    )
    if outcome.get("error"):
        stop(mission, outcome["error"], "error")
    else:
        mission.state.update(
            state="controller_resume",
            message="中间航点已到达，正在规划下一段：" + mission.plan["goal"]["name"],
        )


def recover_arrival(mission, reason, now):
    """Retain the same goal after stopped position verification fails.

    Reuse the correction review and existing planner; never mark this as arrived
    or use the waypoint itself as an AMCL seed. Inspection/Spin position latches
    retain their original acceptance contract.
    """
    if mission.arrival is None or mission.arrival.position_gate is not None:
        return dict(error=reason)
    if mission.arrival_retries >= 2:
        return dict(error='已复核并重新规划2次仍未到点，保持停车：'+reason)
    mission.arrival_retries += 1
    atomic(mission.drive_path, dict(kind='move', monotonic=now,
           run_id=mission.run_id, velocity=[0., 0., 0.]))
    origin=mission.arrival.anchor
    mission.correction_barrier=mission.recovery._completion_barrier()
    mission.correction_result=mission.arrival_result
    mission.arrival=None;mission.last_cmd=None;mission.last_cmd_time=0.
    mission.position_latched=False
    mission.correction_review.begin(origin, mission.local, now, require_translation_constraint=True)
    mission.recovery_kind='localization'
    mission.motion_progress.reset();mission.endpoint_review.reset()
    result=mission.recovery.begin(reason, now, mission.local.get('obstacle_scan',{}).get('wall_time',0))
    mission.state.update(state='correction_wait', message='尚未确认到点；目标保留，停稳复核定位后重新规划')
    mission.event('arrival_recovery_started', reason=reason, attempt=mission.arrival_retries,
                  goal=mission.plan['goal'], map_pose=mission.local.get('map_pose'))
    return result
