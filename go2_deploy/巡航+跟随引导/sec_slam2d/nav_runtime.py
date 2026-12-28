"""SLAM localization + Foxy Navfn/DWB single waypoint navigation.

Only this private-domain coordinator can renew the independent motor gate.
No drive command is sent until an explicit start request with a fresh plan.
"""

from .nav_scene_tracking import recovery_standstill
from sec_common.guidance_policy import guest_speed_profile
from .nav2_actions import Nav2Actions
from .nav_planning_grid import check_path, REVISION as PLANNING_MAP_REVISION
from .nav_maps import publish_navigation_maps, REVISION as MAP_TOPICS_REVISION
from .mission_context import MissionContext
from . import mission_transitions

from .nav_checks import read, startup_alignment_reason
from .nav_execution import execution_for, execution_heartbeat, REVISION as EXECUTION_REVISION
from .nav_arrival import ArrivalCheck
import argparse, json, math, os, signal, subprocess, time, uuid
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from .live_map import atomic
from .live_math import wrap
from .nav_config import (
    HEADING_MAX_RPS,
    supported_velocity,
    limit_path_velocity,
    parameters,
    speed_profile,
    MIN_PATH_CLEARANCE,
    ROBOT_LENGTH,
    ROBOT_WIDTH,
    FOOTPRINT_PADDING,
)
from .nav_config import (
    GOAL_XY_TOLERANCE,
    ARRIVAL_XY_TOLERANCE,
    ARRIVAL_YAW_TOLERANCE,
    ARRIVAL_SETTLED_YAW_TOLERANCE,
    ARRIVAL_SETTLED_XY_TOLERANCE,
)
from .nav_observations import cell_value, direction
from .amcl_support import REVISION
from .localization_guard import (
    LocalizationPause,
    TrackingMonitor,
    tracking_status,
    TRACKING_POLICY,
    limit_tracking_velocity,
    quality_summary,
)
from .nav_progress import MotionProgress, EndpointReview, goal_window
from .nav_recovery import ControllerRecovery, recoverable_controller_failure, begin_blocked_replan
from .nav_observations import path_blocked
from .nav_network_recovery import (
    NetworkPause, update_network_pause, request_network_resume,
    REVISION as NETWORK_RECOVERY_REVISION,
)
from .nav_correction import CorrectionReview, correction_level, localization_correction

from .nav_patrol import PatrolRoute, PassageCheck
from .nav_goal_policy import (
    observation_key,
    observation_due,
    REVISION as GOAL_POLICY_REVISION,
)
from .nav_heading import TerminalSpin, path_heading

CONTROL_REVISION = "nav2_owner_20261028"
# Optional observation plugin: disabled feature follows the original patrol path.
try:
    from .nav_inspection import (
        Observation,
        load_settings as inspection_settings,
        REVISION as INSPECTION_REVISION,
    )
except ImportError:
    Observation = None
    INSPECTION_REVISION = None


def main():
    import rclpy
    from rclpy.parameter import Parameter
    from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
    from rclpy.action import ActionClient
    from lifecycle_msgs.srv import ChangeState
    from lifecycle_msgs.msg import Transition
    from rcl_interfaces.srv import SetParameters
    from nav2_msgs.action import ComputePathToPose, FollowPath, Spin
    from nav_msgs.msg import OccupancyGrid, Path as RosPath
    from geometry_msgs.msg import Twist, PoseStamped, PolygonStamped

    mission = MissionContext()
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    mission.root = Path(a.session).resolve()
    mission.root.relative_to(
        Path("/home/unitree/nav_thesis_sec/slam2d_ws/live_sessions")
    )
    mission.drive_path = mission.root / (
        "drive_preview.json" if a.dry_run else "drive.json"
    )
    if (
        os.environ.get("ROS_DOMAIN_ID") != "164"
        or os.environ.get("ROS_LOCALHOST_ONLY") != "1"
    ):
        raise RuntimeError("Private domain required")
    cfg = read(mission.root / "navigation.json")
    mission.speeds = speed_profile(cfg.get("speeds"))
    grid = read(mission.root / "parent_map/occupancy_grid.json")
    data = np.array(grid["data"]).reshape(grid["h"], grid["w"])
    clearance = distance_transform_edt((data >= 0) & (data <= 19)) * grid["resolution"]
    (mission.root / "requests").mkdir(exist_ok=True)
    (mission.root / "responses").mkdir(exist_ok=True)
    (mission.root / "nav2.yaml").write_text(json.dumps(parameters(mission.speeds)))
    mission.state = dict(
        state="starting",
        revision=REVISION,
        guidance_contract_revision="guest_permit_v1",
        task_execution_policy=EXECUTION_REVISION,
        onboard_guidance_available=True,
        reception_contract_revision="nav2_reception_v2",
        map_id=cfg["map_id"],
        planning_map_policy=PLANNING_MAP_REVISION,
        session_id=mission.root.name,
        motion_enabled=False,
        message="正在启动定位与路径规划",
        pose=None,
        plan=None,
        body={},
        alignment={},
        max_speed_mps=mission.speeds["linear_mps"],
        max_yaw_rate_rps=mission.speeds["angular_rps"],
        applied_speeds=mission.speeds.copy(),
        footprint_model=dict(
            length_m=ROBOT_LENGTH, width_m=ROBOT_WIDTH, padding_m=FOOTPRINT_PADDING
        ),
        controller="DWB",
        tracking_policy=TRACKING_POLICY,
        avoidance="local_trajectory_sampling",
        safety={},
        dry_run=a.dry_run,
    )
    running = [True]
    processes = []
    logs = []
    mission.plan = None
    mission.handle = None
    mission.result = None
    mission.run_id = None
    mission.last_cmd = None
    mission.last_cmd_time = 0.0
    mission.local = {}
    mission.body = {}
    last_read = 0.0
    last_write = 0.0
    started = time.monotonic()
    last_pose = None
    motion_started = 0.0
    mission.arrival = None
    mission.arrival_result = None
    mission.terminal_retries = 0
    mission.patrol = None
    mission.passage = PassageCheck()
    mission.position_latched = False
    mission.observation = None
    mission.inspection_config = None
    observation_grid = None
    mission.observed_goals = set()
    mission.state["inspection_revision"] = INSPECTION_REVISION
    mission.state["goal_policy_revision"] = GOAL_POLICY_REVISION
    mission.terminal_spin = None
    mission.localization_pause = LocalizationPause(timeout=None)
    mission.tracking_monitor = TrackingMonitor()
    mission.motion_progress = MotionProgress()
    mission.network_pause = NetworkPause()
    mission.state["network_recovery_policy"] = NETWORK_RECOVERY_REVISION
    mission.endpoint_review = EndpointReview()
    mission.state["controller_policy"] = "live_lidar_bounded_recovery_v1"
    mission.state["avoidance"] = "odom_live_lidar"
    mission.recovery = None
    mission.recovery_kind = "obstacle"
    mission.correction_result = None
    mission.correction_review = CorrectionReview(timeout=None)
    from .nav_relocalization import request as request_relocalization
    mission.correction_review.request_relocalization = lambda pose: request_relocalization(mission, pose)
    mission.state["correction_policy"] = "diagnostic_except_discontinuity_v1"
    mission.state["icp_mode"] = "manual_preview_only"
    preview_process = None

    def cancel_preview():
        nonlocal preview_process
        if preview_process is not None and preview_process.poll() is None:
            try:
                os.killpg(preview_process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                preview_process.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                os.killpg(preview_process.pid, signal.SIGKILL)
                preview_process.wait(timeout=0.5)
        preview_process = None
        if (mission.state.get("icp") or {}).get("state") == "pending":
            mission.state["icp"].update(state="rejected", message="手动对比已取消")

    mission.cancel_preview = cancel_preview
    pose_trace = open(mission.root / "navigation_events.jsonl", "a", buffering=1)

    def event(event_name, **data):
        row = dict(event=event_name, wall_time=time.time(), run_id=mission.run_id)
        row.update(data)
        pose_trace.write(json.dumps(row, ensure_ascii=False) + "\n")

    mission.event = event
    rclpy.init()
    node = rclpy.create_node("sec_single_waypoint")
    node.set_parameters([Parameter("use_sim_time", value=True)])
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: running.__setitem__(0, False))
    map_publishers = publish_navigation_maps(node, grid)
    mission.state["map_topics_policy"] = MAP_TOPICS_REVISION
    planner = ActionClient(node, ComputePathToPose, "compute_path_to_pose")
    controller = ActionClient(node, FollowPath, "follow_path")
    spinner = ActionClient(node, Spin, "spin")

    def send_spin(target):
        return actions.send_spin(target)

    mission.send_spin = send_spin

    def spin_velocity(msg):
        if mission.terminal_spin is not None:
            mission.terminal_spin.receive_velocity(
                [float(msg.linear.x), float(msg.linear.y), float(msg.angular.z)],
                time.monotonic(),
            )

    spin_sub = node.create_subscription(
        Twist, "/sec_nav/final_spin_cmd_vel", spin_velocity, 1
    )

    def velocity(msg):
        now = time.monotonic()
        mission.last_cmd = [
            float(msg.linear.x),
            float(msg.linear.y),
            float(msg.angular.z),
        ]
        gap = now - mission.last_cmd_time if mission.last_cmd_time else 0.0
        mission.state["velocity_stream"] = dict(
            count=mission.state.get("velocity_stream", {}).get("count", 0) + 1,
            last_gap_s=gap,
            max_gap_s=max(
                gap, mission.state.get("velocity_stream", {}).get("max_gap_s", 0.0)
            ),
            velocity=mission.last_cmd,
            wall_time=time.time(),
        )
        mission.last_cmd_time = now

    # A newer brake/turn command supersedes queued old velocities.
    sub = node.create_subscription(Twist, "/sec_nav/cmd_vel", velocity, 1)

    def costmap_view(msg):
        nonlocal observation_grid
        view = mission.state["safety"]
        now = time.time()
        if now - view.get("wall_time", 0) < 0.08 or msg.header.frame_id not in (
            "sec_live_map",
            "sec_live_odom",
        ):
            return
        values = np.asarray(msg.data).reshape(msg.info.height, msg.info.width)

        def runs(mask):
            out = []
            for y, row in enumerate(mask):
                edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
                out.extend(
                    [[y, int(a), int(b)] for a, b in zip(edges[::2], edges[1::2])]
                )
            return out

        q = msg.info.origin.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        observation_grid = dict(
            wall_time=now,
            frame=msg.header.frame_id,
            resolution=msg.info.resolution,
            origin=[msg.info.origin.position.x, msg.info.origin.position.y],
            origin_yaw=yaw,
            w=msg.info.width,
            h=msg.info.height,
            values=values,
        )
        view.update(
            wall_time=now,
            frame=msg.header.frame_id,
            resolution=msg.info.resolution,
            origin=[msg.info.origin.position.x, msg.info.origin.position.y],
            origin_yaw=yaw,
            w=msg.info.width,
            h=msg.info.height,
            blocked=runs(values >= 99),
            occupied=runs(values == 100),
            live_only=[],
            source="live_lidar",
        )

    def footprint_view(msg):
        if msg.header.frame_id in ("sec_live_map", "sec_live_odom"):
            mission.state["safety"].update(
                footprint=[[p.x, p.y] for p in msg.polygon.points],
                footprint_frame=msg.header.frame_id,
                footprint_wall_time=time.time(),
            )

    def trajectory_view(msg):
        if msg.header.frame_id in ("sec_live_map", "sec_live_odom"):
            mission.state["safety"].update(
                trajectory=[[p.pose.position.x, p.pose.position.y] for p in msg.poses],
                trajectory_frame=msg.header.frame_id,
                trajectory_wall_time=time.time(),
            )

    mapq = QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    safety_subs = [
        node.create_subscription(
            OccupancyGrid, "/local_costmap/costmap", costmap_view, mapq
        ),
        node.create_subscription(
            PolygonStamped, "/local_costmap/published_footprint", footprint_view, 1
        ),
        node.create_subscription(RosPath, "/local_plan", trajectory_view, 1),
    ]

    def launch(name, cmd, env=None):
        f = open(mission.root / (name + ".log"), "wb")
        logs.append(f)
        p = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
        processes.append((name, p))
        return p

    def stop(message, phase="stopped"):
        return mission_transitions.stop(mission, message, phase)

    def begin_arrival(reason, position_gate=None):
        return mission_transitions.begin_arrival(mission, reason, position_gate=position_gate)

    def start_heading(reason):
        return mission_transitions.start_heading(mission, reason)

    def start_observation():
        return mission_transitions.start_observation(mission)

    def next_patrol_leg(reason):
        return mission_transitions.next_patrol_leg(mission, reason)

    def terminal_quality(monitor, stage, now):
        tracking = monitor.evaluate(mission.local, now)
        previous = mission.state.get("tracking") or {}
        keys = ("ready", "reason", "evidence_source")
        if (tuple(previous.get(k) for k in keys) != tuple(tracking.get(k) for k in keys)
                or previous.get("terminal_stage") != stage):
            mission.event("terminal_quality_transition", stage=stage, tracking=tracking)
        tracking["terminal_stage"] = stage
        return tracking

    def snapshot():
        if mission.patrol:
            mission.state["patrol"] = mission.patrol.status()
        command = (
            None
            if mission.state.get("state")
            in (
                "localization_wait",
                "correction_wait",
                "endpoint_review",
                "obstacle_wait",
                "replanning",
                "controller_resume",
                "verifying",
            )
            else mission.last_cmd
        )
        mission.state["safety"]["map_to_odom"] = mission.local.get("map_to_odom")
        mission.state.update(
            wall_time=time.time(),
            pose=mission.local.get("map_pose"),
            alignment=(mission.local.get("resume") or {}).get("alignment") or {},
            body=mission.body,
            source_age_s=time.time() - mission.local.get("wall_time", 0),
            cloud_age_s=mission.local.get("cloud_age_s"),
        )
        mission.state["localization"] = mission.local.get("localization", {})
        mission.state["obstacle_scan"] = mission.local.get("obstacle_scan", {})
        if preview_process is not None:
            preview = read(mission.root / "ICP_RESULT.json")
            if preview.get("id") == mission.state.get("icp_request_id"):
                mission.state["icp"] = preview
            if (
                preview_process.poll() is not None
                and (mission.state.get("icp") or {}).get("state") == "pending"
            ):
                mission.state["icp"].update(
                    state="rejected", message="手动对比进程已结束，请查看对比日志"
                )
        mission.state["turn"] = dict(
            requested=direction(command[2]) if command else "straight",
            feedback=direction((mission.body.get("sport") or {}).get("yaw_speed", 0.0)),
            command_rps=command[2] if command else 0.0,
            feedback_rps=(mission.body.get("sport") or {}).get("yaw_speed"),
            active=mission.state["motion_enabled"],
        )
        atomic(mission.root / "navigation_status.json", mission.state)
        if mission.state["motion_enabled"]:
            mission.event(
                "pose",
                source_stamp=mission.local.get("source_stamp"),
                map_pose=mission.local.get("map_pose"),
                odom_pose=mission.local.get("pose"),
                map_to_odom=mission.local.get("map_to_odom"),
                velocity=mission.last_cmd,
                correction=mission.state.get("localization_correction"),
                localization_quality=quality_summary(mission.local),
                tracking_mode=(mission.state.get("tracking") or {}).get("mode"),
            )

    def inputs():
        nonlocal last_read
        if time.monotonic() - last_read > 0.05:
            mission.local = read(mission.root / "localization.json")
            mission.body = read(mission.root / "body.json")
            last_read = time.monotonic()

    def quality(tracking=False):
        if (
            time.time() - mission.local.get("wall_time", 0) > 1.5
            or mission.local.get("state") == "stopped"
        ):
            return "定位数据中断"
        if (
            mission.local.get("cloud_age_s")
            if mission.local.get("cloud_age_s") is not None
            else 99
        ) > 1.3:
            return "雷达数据延迟"
        align = (mission.local.get("resume") or {}).get("alignment") or {}
        # The live localization producer already combines current scan/map
        # evidence and AMCL readiness in tracking_ready. Do not impose its
        # additional three-second dwell again on every plan and restart.
        if not tracking and (not align.get("tracking_ready")):
            return startup_alignment_reason(mission.local)
        if not mission.local.get("map_pose"):
            return "尚未获得地图位置"
        if time.time() - mission.local.get("obstacle_scan", {}).get("wall_time", 0) > 1:
            return "实时避障扫描中断"
        if mission.local.get("obstacle_scan", {}).get("observed_bins", 0) < 10:
            return "实时避障有效回波不足，保持停车"
        if time.time() - mission.state["safety"].get("wall_time", 0) > 1.5:
            return "正在等待新鲜的实时障碍图"
        return None

    def active_error(include_heartbeat=True):
        error = quality(tracking=True)
        lease = read(mission.root / "lease.json")
        mission.state["heartbeat"] = execution_heartbeat(
            mission.state.get('execution'), mission.run_id, lease)
        if include_heartbeat and not error and (not mission.state["heartbeat"]["valid"]):
            error = "控制心跳未及时到达机器狗，已停车"
        if not error and (
            time.time() - mission.body.get("wall_time", 0) > 1
            or not mission.body.get("ready")
        ):
            error = mission.body.get("inhibit") or "机身反馈中断"
        if not error and mission.run_id in mission.body.get("blocked_runs", []):
            error = "运动守护已停车：" + (mission.body.get("last_stop") or {}).get(
                "reason", "请重新规划后启动"
            )
        return error

    def wait(future, seconds=10):
        until = time.monotonic() + seconds
        while (
            not future.done()
            and time.monotonic() < until
            and running[0]
            and (not (mission.root / "SHUTDOWN").exists())
        ):
            rclpy.spin_once(node, timeout_sec=0.02)
            inputs()
            snapshot()
            if (mission.root / "STOP_NAV").exists():
                raise RuntimeError("操作已被停止")
        if (
            not running[0]
            or (mission.root / "SHUTDOWN").exists()
            or (mission.root / "STOP_NAV").exists()
        ):
            raise RuntimeError("操作已被停止")
        if not future.done():
            raise RuntimeError("ROS 操作超时")
        return future.result()

    actions = Nav2Actions(node, PoseStamped, spinner, Spin, ChangeState, wait)

    def transition(name, number):
        return actions.transition(name, number)

    def apply_speeds(requested):
        requested = speed_profile(requested)
        if mission.state.get("controller_ready") is False:
            raise RuntimeError("控制器速度配置未完成，请结束定位后重新启动")
        if requested == mission.speeds:
            return
        atomic(mission.drive_path, dict(kind="stop", monotonic=time.monotonic()))
        mission.state.update(
            state="configuring", controller_ready=False, message="正在应用本次导航速度"
        )
        snapshot()
        transition("controller_server", Transition.TRANSITION_DEACTIVATE)
        transition("controller_server", Transition.TRANSITION_CLEANUP)
        values = parameters(requested)["controller_server"]["ros__parameters"][
            "FollowPath"
        ]
        client = node.create_client(SetParameters, "/controller_server/set_parameters")
        try:
            if not client.wait_for_service(timeout_sec=3):
                raise RuntimeError("控制器参数服务不可用")
            request = SetParameters.Request()
            request.parameters = [
                Parameter(plugin + "." + k, value=values[k]).to_parameter_msg()
                for plugin in ("FollowPath", "TransitPath")
                for k in (
                    "max_vel_x",
                    "max_speed_xy",
                    "max_vel_theta",
                    "acc_lim_theta",
                    "decel_lim_theta",
                    "vx_samples",
                )
            ]
            reply = wait(client.call_async(request), 5)
            if len(reply.results) != len(request.parameters) or not all(
                (v.successful for v in reply.results)
            ):
                raise RuntimeError("控制器拒绝速度设置")
        finally:
            node.destroy_client(client)
        transition("controller_server", Transition.TRANSITION_CONFIGURE)
        transition("controller_server", Transition.TRANSITION_ACTIVATE)
        transition("sec_heading_server", Transition.TRANSITION_DEACTIVATE)
        transition("sec_heading_server", Transition.TRANSITION_CLEANUP)
        client = node.create_client(SetParameters, "/sec_heading_server/set_parameters")
        try:
            if not client.wait_for_service(timeout_sec=3):
                raise RuntimeError("末端转向参数服务不可用")
            request = SetParameters.Request()
            request.parameters = [
                Parameter(
                    "max_rotational_vel", value=min(HEADING_MAX_RPS, requested["angular_rps"])
                ).to_parameter_msg()
            ]
            reply = wait(client.call_async(request), 5)
            if not reply.results or not all((v.successful for v in reply.results)):
                raise RuntimeError("末端转向拒绝速度设置")
        finally:
            node.destroy_client(client)
        transition("sec_heading_server", Transition.TRANSITION_CONFIGURE)
        transition("sec_heading_server", Transition.TRANSITION_ACTIVATE)
        mission.speeds = requested
        cfg["speeds"] = mission.speeds
        atomic(mission.root / "navigation.json", cfg)
        (mission.root / "nav2.yaml").write_text(json.dumps(parameters(mission.speeds)))
        mission.state.update(
            controller_ready=True,
            applied_speeds=mission.speeds.copy(),
            max_speed_mps=mission.speeds["linear_mps"],
            max_yaw_rate_rps=mission.speeds["angular_rps"],
        )
        mission.event("speed_settings", speeds=mission.speeds)

    def pose_msg(goal):
        return actions.pose_msg(goal)

    def safe_path(path):
        xy = np.array([[p.pose.position.x, p.pose.position.y] for p in path.poses])
        return check_path(grid, clearance, xy, MIN_PATH_CLEARANCE)

    def recovery_plan():
        g = ComputePathToPose.Goal()
        g.pose = pose_msg(mission.plan["goal"])
        g.planner_id = "GridBased"
        return planner.send_goal_async(g)

    def recovery_path(path):
        if path.poses:
            path.poses[-1] = pose_msg(mission.plan["goal"])
        xy, margin = safe_path(path)
        return dict(
            path=path,
            xy=xy.tolist(),
            clearance_m=margin,
            length_m=float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()),
        )

    def recovery_follow(path):
        g = FollowPath.Goal()
        g.path = path
        g.controller_id = (
            "TransitPath" if mission.plan["goal"].get("position_only") else "FollowPath"
        )
        mission.state["controller_log_offset"] = (
            (mission.root / "controller_server.log").stat().st_size
        )
        return controller.send_goal_async(g)

    mission.recovery = ControllerRecovery(recovery_plan, recovery_path, recovery_follow,
        needs_alignment=lambda prepared: path_heading(prepared,mission.local,mission.plan['goal']) is not None)
    try:
        (mission.root / "nav_ros_logs").mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, ROS_LOG_DIR=str(mission.root / "nav_ros_logs"))
        launch(
            "localizer",
            [
                "python3",
                "-B",
                "-m",
                "sec_slam2d.live_map",
                "--session",
                str(mission.root),
                "--duration",
                "0",
            ],
            env,
        )
        gate_env = dict(os.environ)
        gate_env.pop("CYCLONEDDS_URI", None)
        gate_env.update(
            ROS_DOMAIN_ID="0",
            ROS_LOCALHOST_ONLY="0",
            LD_LIBRARY_PATH="/home/unitree/cyclonedds_ws/install/cyclonedds/lib",
            PYTHONPATH="/home/unitree/.local/lib/python3.8/site-packages",
        )
        launch(
            "motion_gate",
            [
                "python3",
                "-B",
                "-m",
                "sec_slam2d.nav_gate",
                "--session",
                str(mission.root),
            ]
            + (["--observe-only"] if a.dry_run else []),
            gate_env,
        )
        for name, package in [
            ("planner_server", "nav2_planner"),
            ("controller_server", "nav2_controller"),
        ]:
            args = [
                "/opt/ros/foxy/lib/" + package + "/" + name,
                "--ros-args",
                "--params-file",
                str(mission.root / "nav2.yaml"),
                "-r",
                "__node:=" + name,
            ]
            if name == "controller_server":
                args += ["-r", "cmd_vel:=/sec_nav/cmd_vel"]
            launch(name, args, env)
        launch(
            "sec_heading_server",
            [
                "/opt/ros/foxy/lib/nav2_recoveries/recoveries_server",
                "--ros-args",
                "--params-file",
                str(mission.root / "nav2.yaml"),
                "-r",
                "__node:=sec_heading_server",
                "-r",
                "cmd_vel:=/sec_nav/final_spin_cmd_vel",
            ],
            env,
        )
        atomic(mission.root / "nav_pids.json", {name: p.pid for name, p in processes})
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline and (not mission.local.get("pose")):
            rclpy.spin_once(node, timeout_sec=0.05)
            inputs()
            snapshot()
        if not mission.local.get("pose"):
            raise RuntimeError("没有收到实时雷达里程计")
        for name in ("planner_server", "controller_server", "sec_heading_server"):
            transition(name, Transition.TRANSITION_CONFIGURE)
            transition(name, Transition.TRANSITION_ACTIVATE)
        mission.state.update(
            state="localizing", message="请确认地图上的机身位置与雷达墙线"
        )
        while (
            running[0]
            and (not (mission.root / "SHUTDOWN").exists())
        ):
            rclpy.spin_once(node, timeout_sec=0.015)
            inputs()
            now = time.monotonic()
            exited = [name for name, p in processes if p.poll() is not None]
            if exited:
                raise RuntimeError("导航组件退出：" + ",".join(exited))
            if (mission.root / "STOP_NAV").exists():
                stop("已停止导航")
                (mission.root / "STOP_NAV").unlink()
            if mission.state["state"] in ("localizing", "ready"):
                mission.state.update(
                    state="localizing" if quality() else "ready",
                    message=quality() or "定位就绪，可以选择航点并预览路径",
                )
            elif mission.state["state"] in ("error", "stopped"):
                mission.state["localization_recovered"] = not quality()
            for request in sorted((mission.root / "requests").glob("*.json"))[:1]:
                req = read(request)
                request.unlink()
                rid = req.get("id")
                kind = req.get("kind")
                stage = "request"
                log_offset = 0
                try:
                    if now - req.get("monotonic", 0) > 10:
                        raise RuntimeError("请求已过期")
                    if kind == "stand":
                        if a.dry_run:
                            raise RuntimeError("只读诊断不能发送起身命令")
                        if mission.state["motion_enabled"] or mission.arrival:
                            raise RuntimeError("请先停止导航或等待到点检查")
                        atomic(
                            mission.root / "drive.json",
                            dict(kind="stand", nonce=rid, monotonic=now),
                        )
                        reply = dict(message="起身请求已发送")
                    elif kind == "icp_preview":
                        if mission.state["motion_enabled"] or mission.arrival:
                            raise RuntimeError("请先停车，再进行 ICP 对比")
                        if quality(tracking=True):
                            raise RuntimeError(quality(tracking=True))
                        mission.cancel_preview()
                        iid = uuid.uuid4().hex
                        mission.state["icp_request_id"] = iid
                        atomic(
                            mission.root / "ICP_REQUEST.json",
                            dict(
                                id=iid,
                                session_id=mission.root.name,
                                apply=False,
                                monotonic=time.monotonic(),
                            ),
                        )
                        mission.state["icp"] = dict(
                            id=iid,
                            state="pending",
                            message="独立进行手动 ICP 对比，不修改定位",
                        )
                        with (mission.root / "icp_preview.log").open("ab") as log:
                            env = dict(
                                os.environ,
                                OPENBLAS_NUM_THREADS="1",
                                OMP_NUM_THREADS="1",
                            )
                            preview_process = subprocess.Popen(
                                [
                                    "python3",
                                    "-B",
                                    "-m",
                                    "sec_slam2d.icp_preview",
                                    "--session",
                                    str(mission.root),
                                    "--request-id",
                                    iid,
                                ],
                                stdin=subprocess.DEVNULL,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                start_new_session=True,
                                env=env,
                            )
                        reply = dict(
                            request_id=iid,
                            message="手动 ICP 对比已开始，本次不修改定位",
                        )
                    elif kind == "turn_plan":
                        if mission.state["motion_enabled"] or mission.arrival:
                            raise RuntimeError("请先等待当前动作结束")
                        if quality():
                            raise RuntimeError(quality())
                        from .nav_reception import turn_plan
                        mission.cancel_preview()
                        mission.patrol = None
                        mission.state.pop('patrol', None)
                        mission.plan = turn_plan(mission.local, req.get('revision'), now)
                        pose = mission.plan['start']
                        mission.state['plan'] = dict(
                            id=mission.plan['id'], revision=mission.plan['revision'],
                            goal=mission.plan['goal'], xy=[pose[:2], pose[:2]],
                            length_m=0., turn_only=True)
                        mission.state.update(state='planned', message='原地转身已准备，等待接待任务启动')
                        reply = mission.state['plan']
                    elif kind in ("plan", "patrol_plan"):
                        if mission.state["motion_enabled"] or mission.arrival:
                            raise RuntimeError("请先停止当前导航或等待到点检查")
                        mission.plan = None
                        mission.state["plan"] = None
                        mission.state.pop("planning_failure", None)
                        stage = "localization"
                        mission.patrol = None
                        mission.state.pop("patrol", None)
                        if kind == "patrol_plan":
                            mission.patrol = PatrolRoute(
                                req["goals"], req.get("loop", False)
                            )
                            mission.state["patrol"] = mission.patrol.status()
                            req["goal"] = mission.patrol.goal()
                            for point in mission.patrol.goals:
                                value = cell_value(grid, [point["x"], point["y"]])
                                if value is None or not 0 <= value <= 19:
                                    raise RuntimeError(
                                        point["name"] + "落在地图障碍或未知区域"
                                    )
                        goal = req["goal"]
                        mission.event(
                            "planning_request",
                            goal=goal,
                            map_pose=mission.local.get("map_pose"),
                            alignment={
                                k: v
                                for k, v in (
                                    (mission.local.get("resume") or {}).get("alignment")
                                    or {}
                                ).items()
                                if k != "xy"
                            },
                        )
                        if quality():
                            raise RuntimeError(quality())
                        stage = "endpoints"
                        for name, xy in [
                            ("起点", mission.local["map_pose"]),
                            ("目标点", [goal["x"], goal["y"]]),
                        ]:
                            value = cell_value(grid, xy)
                            if value is None or not 0 <= value <= 19:
                                raise RuntimeError(
                                    name + "落在地图障碍或未知区域，请检查定位和航点"
                                )
                        stage = "global_planner"
                        log_offset = (
                            (mission.root / "planner_server.log").stat().st_size
                        )
                        goal = req["goal"]
                        g = ComputePathToPose.Goal()
                        g.pose = pose_msg(goal)
                        g.planner_id = "GridBased"
                        h = wait(planner.send_goal_async(g))
                        if not h.accepted:
                            raise RuntimeError("规划器拒绝请求")
                        response = wait(h.get_result_async())
                        if response.status != 4:
                            raise RuntimeError(
                                "全局规划失败：请检查起点、目标点附近的新增障碍及通道连通性"
                            )
                        if response.result.path.poses:
                            response.result.path.poses[-1] = pose_msg(goal)
                        stage = "path_clearance"
                        xy, margin = safe_path(response.result.path)
                        pid = uuid.uuid4().hex
                        mission.plan = dict(
                            id=pid,
                            path=response.result.path,
                            created=now,
                            start=mission.local["map_pose"],
                            goal=goal,
                            revision=req["revision"],
                        )
                        mission.state["plan"] = dict(
                            id=pid,
                            xy=xy.tolist(),
                            goal=goal,
                            revision=req["revision"],
                            length_m=float(
                                np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()
                            ),
                            clearance_m=margin,
                        )
                        mission.state["plan"]["mission"] = (
                            "patrol" if mission.patrol else "single"
                        )
                        mission.state.update(
                            state="planned",
                            message=(
                                "巡航首段路径已生成；后续航段到点后自动规划"
                                if mission.patrol
                                else "路径已生成，确认后可前往选中航点"
                            ),
                        )
                        reply = mission.state["plan"]
                        mission.event(
                            "planning_success",
                            goal=goal,
                            clearance_m=margin,
                            length_m=mission.state["plan"]["length_m"],
                        )
                    elif kind == "start":
                        from .nav_guidance import valid_id
                        guidance_requires_guest = req.get("guidance_requires_guest", True)
                        if type(guidance_requires_guest) is not bool:
                            raise ValueError("Guest supervision must be boolean")
                        guidance_id = req.get("guidance_id")
                        if guidance_id is not None and not valid_id(guidance_id):
                            raise RuntimeError("引导任务编号无效")
                        onboard_binding=None
                        if req.get('onboard_guest') is not None:
                            if not guidance_id or not guidance_requires_guest:
                                raise ValueError('机载监督必须属于引导任务')
                            from .onboard_guest import validate_start
                            onboard_binding=validate_start(req['onboard_guest'])
                        if mission.state["motion_enabled"] or mission.arrival:
                            raise RuntimeError("导航正在运行或检查到点")
                        mission.cancel_preview()
                        if (
                            not mission.plan
                            or req.get("plan_id") != mission.plan["id"]
                            or req.get("revision") != mission.plan["revision"]
                            or (now - mission.plan["created"] > 90)
                        ):
                            raise RuntimeError("路径已失效，请重新预览")
                        apply_speeds(guest_speed_profile(speed_profile(req.get("speeds", mission.speeds)),
                            bool(guidance_id) and guidance_requires_guest))
                        inputs()
                        if time.monotonic() - mission.plan["created"] > 90:
                            raise RuntimeError("路径已失效，请重新预览")
                        if quality():
                            raise RuntimeError(quality())
                        if time.time() - mission.body.get(
                            "wall_time", 0
                        ) > 1 or not mission.body.get("ready"):
                            raise RuntimeError(
                                mission.body.get("inhibit") or "机身状态未就绪"
                            )
                        if (
                            math.hypot(
                                *np.array(mission.local["map_pose"][:2])
                                - np.array(mission.plan["start"][:2])
                            )
                            > 0.2
                            or abs(
                                wrap(
                                    mission.local["map_pose"][2]
                                    - mission.plan["start"][2]
                                )
                            )
                            > 0.3
                        ):
                            raise RuntimeError("机身位置已改变，请重新预览路径")
                        turn_only = mission.plan.get('turn_only') is True
                        # Reception legs keep the rear camera on the guest;
                        # normal navigation retains its configured ring-photo policy.
                        mission.inspection_config = None if turn_only or guidance_id else (
                            inspection_settings(mission.root.parent.parent)
                            if Observation is not None
                            else None
                        )
                        mission.last_cmd = None
                        mission.last_cmd_time = 0
                        mission.state.pop("velocity_stream", None)
                        mission.state.pop("arrival_error", None)
                        mission.state.pop("controller_result_status", None)
                        mission.state["controller_log_offset"] = (
                            (mission.root / "controller_server.log").stat().st_size
                        )
                        initial_prepared = dict(path=mission.plan['path'],xy=mission.state['plan']['xy'])
                        initial_alignment = not turn_only and path_heading(initial_prepared,mission.local,mission.plan['goal']) is not None
                        if not initial_alignment and not turn_only:
                            g = FollowPath.Goal()
                            g.path = mission.plan["path"]
                            g.controller_id = "TransitPath" if mission.plan["goal"].get("position_only") else "FollowPath"
                            mission.handle = wait(controller.send_goal_async(g))
                            if not mission.handle.accepted:
                                mission.handle = None
                                raise RuntimeError("控制器拒绝启动")
                            mission.result = mission.handle.get_result_async()
                        mission.recovery.reset()
                        mission.state.pop("recovery", None)
                        mission.state.pop("last_recoverable_stop", None)
                        mission.run_id = uuid.uuid4().hex
                        mission.network_pause.reset()
                        mission.state.pop("network_recovery", None)
                        motion_started = time.monotonic()
                        mission.guidance_contract = (dict(run_id=mission.run_id, guidance_id=guidance_id, requires_guest=guidance_requires_guest, created=motion_started) if guidance_id else None)
                        if onboard_binding is not None:
                            # Visibility/range may change during setup. The local
                            # guest supervisor owns waiting and resuming this run.
                            mission.guidance_contract['onboard_guest']=onboard_binding
                        mission.state['execution'] = execution_for(mission.run_id, mission.guidance_contract)
                        mission.guest_pause=None
                        mission.guidance_armed = False
                        atomic(mission.root / "guidance_run.json", mission.guidance_contract or {})
                        mission.state["guidance_id"] = guidance_id
                        last_pose = None
                        mission.state.pop("localization_correction", None)
                        mission.localization_pause.reset()
                        mission.tracking_monitor.reset()
                        mission.state.pop("localization_pause", None)
                        mission.state.pop("goal_heading_active", None)
                        mission.motion_progress.reset()
                        mission.state.pop("progress", None)
                        mission.endpoint_review.reset()
                        mission.state.pop("endpoint_review", None)
                        mission.correction_review.reset()
                        mission.arrival_retries = 0
                        mission.state["relocalization_attempts"] = 0
                        mission.correction_result = None
                        mission.correction_barrier = None
                        mission.recovery_kind = "obstacle"
                        mission.state.pop("correction_review", None)
                        mission.terminal_retries = 0
                        mission.arrival_result = None
                        mission.state.pop("terminal_retry", None)
                        mission.position_latched = False
                        mission.passage.reset()
                        mission.observed_goals.clear()
                        mission.state.pop("inspection", None)
                        mission.state.pop("terminal_heading", None)
                        mission.state["inspection_enabled_for_run"] = bool(
                            mission.inspection_config
                        )
                        mission.event(
                            "goal_task_policy",
                            inspection_enabled=bool(mission.inspection_config),
                            scope="patrol" if mission.patrol else "single",
                            settings_revision=(mission.inspection_config or {}).get(
                                "revision"
                            ),
                            policy=GOAL_POLICY_REVISION,
                        )
                        if mission.patrol:
                            mission.patrol.active = True
                            mission.state["patrol"] = mission.patrol.status()
                        atomic(
                            mission.root / "lease.json",
                            dict(run_id=mission.run_id, monotonic=motion_started),
                        )
                        mission.state.update(
                            state="moving",
                            motion_enabled=True,
                            run_id=mission.run_id,
                            message="正在前往 " + mission.plan["goal"]["name"],
                        )
                        if turn_only:
                            start_heading('reception_turn')
                        elif initial_alignment:
                            mission_transitions.start_path_heading(mission,initial_prepared,motion_started)
                        mission.event('execution_accepted', execution=mission.state['execution'])
                        reply = dict(run_id=mission.run_id, execution_owner=mission.state['execution']['owner'],
                                     task_execution_policy=EXECUTION_REVISION)
                    elif kind == "resume":
                        if a.dry_run:
                            raise RuntimeError("只读诊断不能恢复运动任务")
                        reply = request_network_resume(mission, req, now)
                    elif kind == "guidance_stop":
                        from .nav_guidance import owns_stop
                        if owns_stop(req,mission.run_id,mission.state.get('guidance_id')):
                            stop("已停止引导")
                        reply = dict(stopped=not mission.state["motion_enabled"])
                    elif kind == "stop":
                        stop("已停止导航")
                        reply = dict(stopped=True)
                    else:
                        raise RuntimeError("不支持的导航指令")
                    atomic(
                        mission.root / "responses" / (rid + ".json"),
                        dict(ok=True, result=reply),
                    )
                except Exception as exc:
                    if kind == "start":
                        stop(str(exc), "error")
                    if kind in ("plan", "patrol_plan") and (
                        not mission.state["motion_enabled"]
                    ):
                        log = ""
                        if locals().get("stage") == "global_planner":
                            with (mission.root / "planner_server.log").open(
                                "rb"
                            ) as stream:
                                stream.seek(log_offset)
                                log = stream.read().decode(errors="replace")[-2500:]
                        failure = dict(
                            stage=locals().get("stage", "request"),
                            message=str(exc),
                            goal=req.get("goal"),
                            pose=mission.local.get("map_pose"),
                            wall_time=time.time(),
                            planner_log=log,
                        )
                        mission.state.update(
                            plan=None,
                            state="stopped",
                            message=str(exc),
                            planning_failure=failure,
                        )
                        mission.plan = None
                        mission.patrol = None
                        mission.state.pop("patrol", None)
                        mission.event("planning_failure", **failure)
                        atomic(
                            mission.root / ("planning_failure_" + rid + ".json"),
                            dict(
                                failure=failure,
                                alignment=mission.state.get("alignment"),
                                localization=mission.local.get("localization"),
                                safety=mission.state["safety"],
                            ),
                        )
                    atomic(
                        mission.root / "responses" / (rid + ".json"),
                        dict(ok=False, error=str(exc)),
                    )
            now = time.monotonic()
            inputs()
            from .nav_guidance import update as update_guidance
            if update_guidance(mission, now, stop):
                if now-last_write > .2:
                    last_write = now
                    snapshot()
                continue
            if mission.state["motion_enabled"]:
                independent_error = active_error(include_heartbeat=False)
                if update_network_pause(
                    mission, now, independent_error, mission.state["heartbeat"],
                    not quality(tracking=True), last_pose, stop,
                ):
                    if now-last_write > .2:
                        last_write = now
                        snapshot()
                    continue
            if mission.observation is not None:
                error = active_error()
                tracking = tracking_status(mission.local)
                mission.state["tracking"] = tracking
                if not error and last_pose:
                    correction = localization_correction(last_pose, mission.local)
                    if correction_level(correction) == "hard":
                        error = "环视期间地图定位大幅跳变，已停止巡航"
                if mission.local.get("pose") and mission.local.get("map_pose"):
                    last_pose = {
                        k: mission.local.get(k)
                        for k in ("map_pose", "pose", "source_stamp")
                    }
                if error:
                    stop(error, "error")
                else:
                    outcome = mission.observation.step(
                        mission.local,
                        mission.body,
                        observation_grid,
                        quality_ok=tracking["ready"] and tracking["mode"] == "normal",
                        controller_stopped=mission.arrival_result is None
                        or mission.arrival_result.done(),
                    )
                    mission.state.update(
                        state="observing",
                        inspection=mission.observation.status(),
                        message=outcome.get("message", "正在环视观察"),
                    )
                    if outcome.get("error"):
                        stop(outcome["error"], "error")
                    else:
                        mission.last_cmd = outcome["velocity"]
                        mission.last_cmd_time = now
                        atomic(
                            mission.drive_path,
                            dict(
                                kind="move",
                                monotonic=now,
                                run_id=mission.run_id,
                                velocity=mission.last_cmd,
                            ),
                        )
                        if outcome.get("done"):
                            mission.event(
                                "inspection_finished",
                                inspection=mission.observation.status(),
                            )
                            mission.observation = None
                            mission.last_cmd = None
                            mission.motion_progress.reset()
                            mission.passage.reset()
                            if mission.patrol and (not mission.patrol.final):
                                next_patrol_leg("inspection_finished")
                            else:
                                start_heading("inspection_finished")
            elif mission.terminal_spin is not None:
                error = active_error()
                tracking = terminal_quality(
                    mission.terminal_spin.evidence_monitor, "heading", now)
                mission.state["tracking"] = tracking
                if mission.local.get("map_pose"):
                    pose = mission.local["map_pose"]
                    mission.state["distance_m"] = math.hypot(
                        pose[0] - mission.plan["goal"]["x"],
                        pose[1] - mission.plan["goal"]["y"],
                    )
                    mission.state["goal_yaw_error_deg"] = math.degrees(
                        abs(wrap(pose[2] - mission.plan["goal"]["yaw"]))
                    )
                if error:
                    stop(error, "error")
                else:
                    outcome = mission.terminal_spin.step(
                        mission.local,
                        mission.body,
                        observation_grid,
                        now,
                        tracking["ready"] and tracking["mode"] == "normal",
                    )
                    mission.state["localization_correction"] = (
                        mission.terminal_spin.last_correction
                    )
                    mission.state.update(
                        state=(
                            "correction_wait"
                            if mission.terminal_spin.phase == "review"
                            else "aligning"
                        ),
                        terminal_heading=mission.terminal_spin.status(now),
                        message=outcome.get("message", "正在调整最终朝向"),
                    )
                    if outcome.get("event"):
                        mission.event(
                            outcome["event"],
                            heading=mission.terminal_spin.status(now),
                            correction=mission.terminal_spin.last_correction,
                            map_pose=mission.local.get("map_pose"),
                        )
                    if outcome.get("error"):
                        stop(outcome["error"], "error")
                    else:
                        mission.last_cmd = outcome["velocity"]
                        mission.last_cmd_time = now
                        atomic(
                            mission.drive_path,
                            dict(
                                kind="move",
                                monotonic=now,
                                run_id=mission.run_id,
                                velocity=mission.last_cmd,
                            ),
                        )
                        if outcome.get("done"):
                            mission.event(
                                "path_spin_completed" if mission.terminal_spin.path_start else "terminal_spin_completed",
                                heading=mission.terminal_spin.status(now),
                                map_pose=mission.local.get("map_pose"),
                            )
                            spin = mission.terminal_spin
                            position_gate = spin.position_gate
                            mission.terminal_spin.cancel()
                            mission.terminal_spin = None
                            if spin.path_start:
                                outcome=mission_transitions.resume_path_heading(mission,spin,now)
                                last_pose=None
                                if outcome.get('error'):stop(outcome['error'],'error')
                            else:
                                begin_arrival("native_spin_completed", position_gate=position_gate)
            elif mission.state["motion_enabled"] and mission.arrival is None:
                error = active_error()
                pose = mission.local.get("map_pose")
                intermediate = bool(mission.patrol and (not mission.patrol.final))
                if not error and pose and mission.local.get('pose'):
                    correction = localization_correction(last_pose, mission.local) if last_pose else None
                    if correction is None:
                        correction = dict(translation_m=0., rotation_rad=0.)
                    mission.state["localization_correction"] = correction
                    level = correction_level(correction)
                    if level == "hard" and (correction["translation_m"] > 2. or correction["rotation_rad"] > .7):
                        error = "地图定位大幅跳变（%.2f 米 / %.1f°），任务已取消；请重新定位" % (
                            correction["translation_m"],
                            math.degrees(correction["rotation_rad"]),
                        )
                if pose and mission.local.get("pose"):
                    last_pose = {
                        k: mission.local.get(k)
                        for k in ("map_pose", "pose", "source_stamp")
                    }
                previous_tracking = mission.state.get("tracking") or {}
                mission.state["tracking"] = mission.tracking_monitor.evaluate(
                    mission.local,
                    now,
                    recovering=mission.localization_pause.started is not None
                    or mission.correction_review.active,
                    waiting=recovery_standstill(
                        mission.body, mission.recovery.active, time.time()),
                )
                tracking = mission.state["tracking"]
                if (
                    previous_tracking.get("mode"),
                    previous_tracking.get("failure_kind"),
                    bool(previous_tracking.get("scene_change")),
                ) != (
                    tracking.get("mode"),
                    tracking.get("failure_kind"),
                    bool(tracking.get("scene_change")),
                ):
                    mission.event("tracking_transition", tracking=tracking,
                                  previous_mode=previous_tracking.get("mode"))
                if (
                    not error
                    and pose
                    and mission.state["tracking"]["ready"]
                    and (mission.state["tracking"]["mode"] == "normal")
                    and (not mission.correction_review.active)
                ):
                    distance = math.hypot(
                        pose[0] - mission.plan["goal"]["x"],
                        pose[1] - mission.plan["goal"]["y"],
                    )
                    if distance <= ARRIVAL_XY_TOLERANCE:
                        mission.position_latched = True
                    elif distance > ARRIVAL_SETTLED_XY_TOLERANCE:
                        mission.position_latched = False
                recheck = (
                    mission.localization_pause.update(
                        mission.state["tracking"]["reason"],
                        (mission.local.get("localization") or {}).get("pose_stamp"),
                        now,
                    )
                    if not error
                    else {}
                )
                if recheck.get("timed_out"):
                    error = (
                        "定位复核超过 %.0f 秒，任务已取消："
                        % mission.localization_pause.timeout
                        + (recheck.get("reason") or "定位未恢复")
                    )
                correction_check = (
                    mission.correction_review.update(
                        mission.local,
                        mission.body,
                        now,
                        localization_ok=mission.state["tracking"]["ready"]
                        and mission.state["tracking"]["mode"] == "normal",
                        controller_stopped=(mission.correction_result is None or mission.correction_result.done())
                        and (mission.arrival_result is None or mission.arrival_result.done())
                        and (not mission.recovery.hold_barrier or mission.recovery.hold_barrier())
                        and (mission.correction_barrier is None or mission.correction_barrier()),
                    )
                    if not error
                    else {}
                )
                if correction_check:
                    mission.state["correction_review"] = correction_check
                    if correction_check.get("error"):
                        error = correction_check["error"]
                    elif correction_check.get("completed"):
                        mission.correction_result = None
                        mission.correction_barrier = None
                        mission.event(
                            "correction_review_completed",
                            review=correction_check,
                            map_pose=pose,
                            quality=quality_summary(mission.local),
                        )
                review = (
                    mission.endpoint_review.update(
                        mission.local,
                        mission.body,
                        mission.plan["goal"],
                        now,
                        localization_ok=mission.state["tracking"]["ready"]
                        and mission.state["tracking"]["mode"] != "caution",
                        suspended=bool(
                            mission.recovery.active
                            or recheck.get("holding")
                            or recheck.get("recovered")
                        ),
                    )
                    if not error and (not intermediate)
                    else {}
                )
                if review.get("timed_out"):
                    error = "终点附近定位复核超时：5 秒内未取得停稳后的新定位，已停车"
                passage_ready = mission.passage.update(
                    pose,
                    mission.plan["goal"],
                    mission.state["plan"]["xy"],
                    mission.local.get("source_stamp"),
                    now,
                    intermediate
                    and (not error)
                    and mission.state["tracking"]["ready"]
                    and (mission.state["tracking"]["mode"] == "normal")
                    and (
                        not (
                            mission.recovery.active
                            or recheck.get("holding")
                            or recheck.get("recovered")
                        )
                    ),
                )
                if (
                    mission.inspection_config
                    and observation_key(
                        mission.run_id, mission.plan["goal"], mission.patrol
                    )
                    not in mission.observed_goals
                ):
                    passage_ready = False
                progress_paused = bool(
                    mission.recovery.active
                    or recheck.get("holding") or recheck.get("recovered")
                    or review.get("holding") or review.get("completed")
                )
                transition_hold = progress_paused or mission.correction_review.active
                observation_ready = bool(
                    not error
                    and mission.state["tracking"]["ready"]
                    and (mission.state["tracking"]["mode"] == "normal")
                    and not transition_hold
                    and observation_due(
                        mission.inspection_config,
                        mission.observed_goals,
                        mission.run_id,
                        mission.plan["goal"],
                        pose,
                        mission.patrol,
                    )
                )
                terminal_ready = bool(
                    not error
                    and mission.position_latched
                    and (not intermediate)
                    and mission.state["tracking"]["ready"]
                    and (mission.state["tracking"]["mode"] == "normal")
                    and not transition_hold
                )
                if (
                    not error
                    and (not observation_ready)
                    and (not terminal_ready)
                    and (not passage_ready)
                    and (not (mission.result and mission.result.done()))
                ):
                    obstruction_check = bool(
                        not transition_hold and not mission.position_latched
                        and mission.state.get("state") == "moving"
                        and mission.handle is not None and mission.result is not None
                        and mission.state["tracking"]["ready"]
                        and mission.state["tracking"]["mode"] == "normal"
                    )
                    obstructed = obstruction_check and path_blocked(
                        observation_grid, mission.state["plan"]["xy"], pose,
                        mission.local.get("map_to_odom"), time.time())
                    error = mission.motion_progress.update(
                        mission.local["pose"],
                        pose,
                        mission.plan["goal"],
                        mission.state["plan"]["xy"],
                        bool(mission.state.get("goal_heading_active"))
                        and (not intermediate),
                        now,
                        paused=progress_paused,
                        position_latched=mission.position_latched,
                        blocked=obstructed, grid_stamp=(observation_grid or {}).get("wall_time"),
                    )
                    mission.state["progress"] = dict(mission.motion_progress.status)
                    mission.recovery.note_progress(mission.motion_progress.status.get("odom_displacement_m", 0.))
                    if not error and obstruction_check and mission.motion_progress.status.get("obstacle_replan"):
                        outcome = begin_blocked_replan(mission, now)
                        mission.motion_progress.clear_obstruction()
                        if outcome.get("error"):error = outcome["error"]
                if error:
                    stop(error, "error")
                elif observation_ready:
                    start_observation()
                elif terminal_ready:
                    start_heading("position_reached")
                elif mission.recovery.active:
                    atomic(
                        mission.drive_path,
                        dict(
                            kind="move",
                            monotonic=now,
                            run_id=mission.run_id,
                            velocity=[0.0, 0.0, 0.0],
                        ),
                    )
                    before = mission.recovery.stage
                    outcome = mission.recovery.step(
                        now,
                        mission.local.get("obstacle_scan", {}).get("wall_time", 0),
                        localization_hold=bool(mission.correction_review.active or recheck.get("holding") or recheck.get("recovered")),
                        allowed=not (
                            mission.correction_review.active
                            or recheck.get("holding")
                            or recheck.get("recovered")
                        )
                        and (
                            mission.arrival_result is None
                            or mission.arrival_result.done()
                        ),
                    )
                    mission.state["recovery"] = mission.recovery.status(now)
                    if outcome.get("error"):
                        stop(outcome["error"], "error")
                    elif outcome.get("aligning"):
                        prepared=outcome['prepared']
                        mission.plan.update(path=prepared['path'],start=list(pose),created=now)
                        mission.state['plan'].update({k:v for k,v in prepared.items() if k!='path'})
                        if not mission_transitions.start_path_heading(mission,prepared,now):
                            mission.recovery.follow_prepared(prepared,now)
                    elif outcome.get("resumed"):
                        mission.handle = outcome["handle"]
                        mission.result = outcome["result"]
                        prepared = outcome["prepared"]
                        mission.arrival_result = None
                        mission.plan.update(
                            path=prepared["path"], start=list(pose), created=now
                        )
                        mission.state["plan"].update(
                            {k: v for k, v in prepared.items() if k != "path"}
                        )
                        mission.last_cmd = None
                        mission.last_cmd_time = 0.0
                        motion_started = now
                        mission.motion_progress.reset()
                        mission.state.pop("goal_heading_active", None)
                        mission.state.update(
                            state="moving",
                            message="已重新规划，继续前往 "
                            + mission.plan["goal"]["name"],
                        )
                        mission.event(
                            (
                                "heading_recovery_resumed"
                                if mission.recovery_kind == "heading"
                                else (
                                    "correction_recovery_resumed"
                                    if mission.recovery_kind == "localization"
                                    else ("network_task_resumed" if mission.recovery_kind == "network"
                                      else "obstacle_recovery_resumed")
                                )
                            ),
                            recovery=mission.state["recovery"],
                            goal=mission.plan["goal"],
                            map_pose=pose,
                            path=mission.state["plan"]["xy"],
                        )
                    else:
                        phase = {
                            "obstacle_wait": "obstacle_wait",
                            "plan_ack": "replanning",
                            "plan_result": "replanning",
                            "follow_ack": "controller_resume",
                            "follow_ready": "controller_resume",
                        }[mission.recovery.stage]
                        message = (
                            "临时受阻，原地等待新雷达"
                            if phase == "obstacle_wait"
                            else (
                                "正在重新规划通往原航点的路径"
                                if phase == "replanning"
                                else "正在恢复路径控制"
                            )
                        )
                        if (
                            mission.recovery_kind == "localization"
                            and phase == "obstacle_wait"
                        ):
                            message = "定位修正已稳定，等待新雷达后重新规划"
                        if mission.recovery_kind == "heading":
                            message = (
                                "停稳后朝向持续超差，正在准备低速补转（第 %d/2 次）"
                                % mission.terminal_retries
                            )
                        if mission.recovery_kind == "patrol":
                            message = (
                                "正在切换到巡航下一点：" + mission.plan["goal"]["name"]
                            )
                        if outcome.get("localization_wait"):
                            message = "恢复中，等待定位复核通过"
                        if mission.correction_review.active:
                            phase = "correction_wait"
                            message = (
                                correction_check.get("reason") or "定位修正后原地复核"
                            ) + "（已等待 %.1f 秒，%d/3 帧；目标保留）" % (
                                correction_check.get("elapsed_s", 0),
                                correction_check.get("samples", 0),
                            )
                        mission.state.update(
                            state=phase,
                            message=message
                            + "（第 %d 次，累计等待 %.1f/%.0f 秒）：%s"
                            % (
                                mission.recovery.attempts,
                                mission.state["recovery"]["elapsed_s"],
                                mission.recovery.max_wait,
                                mission.recovery.reason,
                            ),
                        )
                        if mission.recovery.stage != before:
                            mission.event(
                                "recovery_stage",
                                recovery_kind=mission.recovery_kind,
                                recovery=mission.state["recovery"],
                            )
                elif recheck.get("holding"):
                    if mission.state["state"] != "localization_wait":
                        mission.event(
                            "localization_pause",
                            message=recheck["reason"],
                            localization={
                                k: v
                                for k, v in mission.local.get(
                                    "localization", {}
                                ).items()
                                if k != "candidates"
                            },
                            alignment={
                                k: v
                                for k, v in (
                                    (mission.local.get("resume") or {}).get("alignment")
                                    or {}
                                ).items()
                                if k != "xy"
                            },
                            tracking=mission.state["tracking"],
                        )
                    mission.state.update(
                        state="localization_wait",
                        localization_pause=recheck,
                        message="定位波动，停车保留任务；连续复核通过后继续："
                        + (recheck.get("reason") or "等待稳定数据"),
                    )
                    atomic(
                        mission.drive_path,
                        dict(
                            kind="move",
                            monotonic=now,
                            run_id=mission.run_id,
                            velocity=[0.0, 0.0, 0.0],
                        ),
                    )
                elif recheck.get("recovered"):
                    mission.event(
                        "localization_recovered",
                        map_pose=pose,
                        localization_quality=quality_summary(mission.local),
                        tracking=mission.state["tracking"],
                        review=recheck,
                    )
                    mission.state.update(
                        state="moving",
                        message="定位已恢复，继续前往 " + mission.plan["goal"]["name"],
                    )
                    mission.state.pop("localization_pause", None)
                    mission.last_cmd = None
                    mission.last_cmd_time = 0.0
                    motion_started = now
                    atomic(
                        mission.drive_path,
                        dict(
                            kind="move",
                            monotonic=now,
                            run_id=mission.run_id,
                            velocity=[0.0, 0.0, 0.0],
                        ),
                    )
                elif review.get("holding"):
                    if review.get("started"):
                        mission.event(
                            "endpoint_review_started",
                            map_pose=pose,
                            source_stamp=mission.local.get("source_stamp"),
                            before_quality=review.get("before_quality"),
                        )
                    mission.state.update(
                        state="endpoint_review",
                        endpoint_review=review,
                        message="接近航点，停稳后定位复核；等待新的雷达与 AMCL 结果（本航点仅一次）",
                    )
                    atomic(
                        mission.drive_path,
                        dict(
                            kind="move",
                            monotonic=now,
                            run_id=mission.run_id,
                            velocity=[0.0, 0.0, 0.0],
                        ),
                    )
                elif review.get("completed"):
                    mission.event("endpoint_review_completed", **review)
                    mission.state.update(
                        state="moving",
                        endpoint_review=review,
                        message="终点定位复核完成，继续接近并对准航点朝向",
                    )
                    mission.last_cmd = None
                    mission.last_cmd_time = 0.0
                    motion_started = now
                    atomic(
                        mission.drive_path,
                        dict(
                            kind="move",
                            monotonic=now,
                            run_id=mission.run_id,
                            velocity=[0.0, 0.0, 0.0],
                        ),
                    )
                elif passage_ready:
                    next_patrol_leg("position_only")
                elif mission.result and mission.result.done():
                    status = mission.result.result().status
                    goal = mission.plan["goal"]
                    mission.state["controller_result_status"] = status
                    atomic(
                        mission.drive_path,
                        dict(
                            kind="move",
                            monotonic=now,
                            run_id=mission.run_id,
                            velocity=[0.0, 0.0, 0.0],
                        ),
                    )
                    mission.handle = None
                    mission.result = None
                    mission.last_cmd = None
                    if status == 4:
                        mission_transitions.native_goal_reached(mission)
                    else:
                        message = "控制器结束，未通过到点检查"
                        log = ""
                        if status == 6:
                            with (mission.root / "controller_server.log").open(
                                "rb"
                            ) as stream:
                                stream.seek(
                                    mission.state.get("controller_log_offset", 0)
                                )
                                log = stream.read().decode(errors="replace")[-4000:]
                            message = (
                                "Nav2 进度检查器判定持续 60 秒没有足够平移，已停车"
                                if "Failed to make progress" in log
                                else "路径控制器中止，请查看控制器日志"
                            )
                            if (
                                "No valid trajectories" in log
                                or "No legal trajectories" in log
                                or "No valid trajectory" in log
                            ):
                                message = "实时雷达下没有可通行的局部轨迹，已停车；请查看红色安全区并重新预览路径"
                            if "detected collision ahead" in log:
                                message = "前方预测轨迹进入障碍安全范围，已停车；请检查雷达墙线并重新预览路径"
                        elif status == 5:
                            message = "导航任务已取消"
                        if recoverable_controller_failure(status, log):
                            message = "实时雷达下暂时没有可通行的局部轨迹"
                            mission.state["last_recoverable_stop"] = dict(
                                wall_time=time.time(),
                                message=message,
                                controller_status=status,
                                controller_log=log,
                                map_pose=pose,
                                goal=goal,
                            )
                            mission.event(
                                "obstacle_recovery_started",
                                **mission.state["last_recoverable_stop"]
                            )
                            mission.recovery_kind = "obstacle"
                            outcome = mission.recovery.begin(
                                message,
                                now,
                                mission.local.get("obstacle_scan", {}).get(
                                    "wall_time", 0
                                ),
                            )
                            mission.state["recovery"] = mission.recovery.status(now)
                            if outcome.get("error"):
                                stop(outcome["error"], "error")
                            else:
                                mission.state.update(
                                    state="obstacle_wait",
                                    message="临时受阻，原地等待新雷达后重新规划；目标保留",
                                )
                        else:
                            stop(message, "error")
                elif (
                    mission.last_cmd is not None and now - mission.last_cmd_time < 0.35
                ):
                    vx, vy, w = mission.last_cmd
                    if not supported_velocity(mission.last_cmd):
                        stop("控制器返回不支持的速度", "error")
                    else:
                        if mission.state["tracking"]["mode"] == "caution":
                            mission.state["message"] = mission.state["tracking"]["message"]
                        elif previous_tracking.get("mode") == "caution":
                            mission.state["message"] = "定位结构匹配已恢复，继续前往 " + mission.plan["goal"]["name"]
                        command = limit_tracking_velocity(
                            limit_path_velocity(mission.last_cmd, mission.speeds),
                            mission.state["tracking"],
                        )
                        atomic(
                            mission.drive_path,
                            dict(
                                kind="move",
                                monotonic=now,
                                run_id=mission.run_id,
                                velocity=command,
                                motion_profile=(
                                    "path" if mission.state["tracking"]["mode"] == "normal"
                                    else "protective"
                                ),
                            ),
                        )
                elif now - motion_started > 1:
                    mission.state["velocity_timeout"] = dict(
                        age_s=(
                            None
                            if not mission.last_cmd_time
                            else now - mission.last_cmd_time
                        ),
                        since_start_s=now - motion_started,
                    )
                    stop("控制器速度输出超时", "error")
                if pose and mission.plan:
                    mission.state["distance_m"] = math.hypot(
                        pose[0] - mission.plan["goal"]["x"],
                        pose[1] - mission.plan["goal"]["y"],
                    )
                    mission.state["goal_yaw_error_deg"] = math.degrees(
                        abs(wrap(pose[2] - mission.plan["goal"]["yaw"]))
                    )
                    if mission.state["motion_enabled"] and mission.state["state"] in (
                        "moving",
                        "aligning",
                    ):
                        mission.state["goal_heading_active"] = bool(
                            mission.position_latched and (not intermediate)
                        )
                        if mission.state.get("goal_heading_active"):
                            mission.state.update(
                                state="aligning",
                                message="正在对准 "
                                + mission.plan["goal"]["name"]
                                + " 的指定朝向，还差 %.1f°"
                                % mission.state["goal_yaw_error_deg"],
                            )
            if mission.arrival:
                error = active_error()
                mission.state["tracking"] = terminal_quality(
                    mission.arrival.evidence_monitor, "arrival", now)
                correction = (
                    localization_correction(mission.arrival.anchor, mission.local)
                    if not error
                    else None
                )
                if correction and (correction["translation_m"] > 2. or correction["rotation_rad"] > .7):
                    if mission.arrival.position_gate is None and correction["translation_m"] <= 2. and correction["rotation_rad"] <= .7:
                        outcome = mission_transitions.recover_arrival(mission, "到点复核期间定位变化，原地复核后重新规划", now)
                        if outcome.get("error"):stop(outcome["error"], "error")
                        continue
                    error = "到点复核期间地图定位发生明显变化，已停车；请重新核对定位"
                if error:
                    stop(error, "error")
                else:
                    atomic(
                        mission.drive_path,
                        dict(
                            kind="move",
                            monotonic=now,
                            run_id=mission.run_id,
                            velocity=[0.0, 0.0, 0.0],
                        ),
                    )
                    checked = mission.arrival.update(
                        mission.local, mission.body, mission.state["tracking"]["reason"]
                    )
                    if checked:
                        mission.state["arrival_error"] = checked["error"]
                        mission.event("arrival_verified", **checked)
                        if (
                            checked.get("retry_heading")
                            and mission.terminal_retries < 1
                            and mission.state["tracking"]["ready"]
                            and (mission.state["tracking"]["mode"] == "normal")
                        ):
                            mission.terminal_retries += 1
                            mission.state["terminal_retry"] = dict(
                                attempt=mission.terminal_retries,
                                max_attempts=1,
                                controller="Nav2 Spin",
                            )
                            mission.event(
                                "heading_recovery_started",
                                error=checked["error"],
                                retry=mission.state["terminal_retry"],
                            )
                            start_heading("stopped_heading_outside_tolerance")
                        elif not checked["arrived"] and mission.arrival.position_gate is None:
                            outcome = mission_transitions.recover_arrival(mission, checked["message"], now)
                            if outcome.get("error"):stop(outcome["error"], "error")
                        elif (
                            checked["arrived"]
                            and mission.inspection_config
                            and (
                                observation_key(
                                    mission.run_id, mission.plan["goal"], mission.patrol
                                )
                                not in mission.observed_goals
                            )
                        ):
                            start_observation()
                        elif checked["arrived"] and mission.patrol:
                            next_patrol_leg("final_position_and_heading")
                        else:
                            stop(
                                checked["message"],
                                "arrived" if checked["arrived"] else "error",
                            )
            if now - last_write > 0.2:
                last_write = now
                snapshot()
    except (Exception, KeyboardInterrupt) as exc:
        stop(str(exc) or "导航已中断", "error")
        snapshot()
    finally:
        stop(
            mission.state["message"],
            (
                mission.state["state"]
                if mission.state["state"] in ("error", "arrived")
                else "closed"
            ),
        )
        snapshot()
        (mission.root / "STOP").touch()
        (mission.root / "STOP_GATE").touch()
        for name, p in reversed(processes):
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    p.wait(timeout=12 if name == "localizer" else 8)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
        for f in logs:
            f.close()
        pose_trace.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
