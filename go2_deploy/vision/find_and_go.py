#!/usr/bin/env python3
"""Find-and-go vision mission for Go2 (Cursor/agent flow).

Uses existing agent JSON: wtw with yaw_deg closed-loop for search turns, then wtw dx.

  source .venv_vision/bin/activate
  python vision/find_and_go.py --target chair --camera sim
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vision.adaptive_blur_threshold import AdaptiveBlurThreshold
from vision.camera_intrinsics import CameraIntrinsics
from vision.camera_source import detect_blur, make_camera
from vision.detector import draw_detections, make_detector
from vision.dog_net import local_dog_iface
from vision.lidar_goal import load_bridge, pick_approach_goal

DEFAULT_WEIGHTS = ROOT / "vision" / "models" / "yolov8x-worldv2.pt"
FALLBACK_WEIGHTS = ROOT / "vision" / "models" / "yolov8s-worldv2.pt"
CMD_SCRIPT = ROOT / "scripts" / "send_agent_cmd.sh"
RESULT_FILE = os.environ.get("GO2_AGENT_RESULT_FILE", "/tmp/go2_agent_result.jsonl")
VIS_OUT = "/tmp/go2_vision_debug.jpg"
VIS_DIR = "/tmp/go2_vision_search"
STATE_OUT = "/tmp/go2_vision_state.json"

_cmd_seq = 0


def resolve_weights(path: str | None) -> str:
    if path:
        return path
    if DEFAULT_WEIGHTS.is_file() and DEFAULT_WEIGHTS.stat().st_size > 50_000_000:
        return str(DEFAULT_WEIGHTS)
    if FALLBACK_WEIGHTS.is_file():
        return str(FALLBACK_WEIGHTS)
    return str(DEFAULT_WEIGHTS)


def next_cmd_id(prefix: str = "vision") -> str:
    global _cmd_seq
    _cmd_seq += 1
    return f"{prefix}_{os.getpid()}_{_cmd_seq}"


def send_agent_json(payload: dict) -> str:
    """Append one agent command. Always sets a unique id and returns it."""
    cmd_id = str(payload.get("id") or next_cmd_id())
    body = dict(payload)
    body["id"] = cmd_id
    line = json.dumps(body, ensure_ascii=False)
    try:
        subprocess.run(
            ["bash", str(CMD_SCRIPT), line],
            check=True,
            cwd=str(ROOT),
            timeout=12,
        )
    except subprocess.TimeoutExpired as e:
        print(f"[vision] send timeout id={cmd_id} (SSH mux busy?)", file=sys.stderr)
        raise RuntimeError(f"send_agent_cmd timeout id={cmd_id}") from e
    return cmd_id


def _latest_status_for_id(cmd_id: str) -> str | None:
    """Return latest status string for cmd_id, or None if not seen yet."""
    if not os.path.isfile(RESULT_FILE):
        return None
    try:
        with open(RESULT_FILE, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return None
    latest: str | None = None
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if str(obj.get("id", "")) != cmd_id:
            continue
        latest = str(obj.get("status", ""))
    return latest


def wait_agent_cmd(cmd_id: str, timeout_s: float = 90.0, settle_s: float = 0.15) -> bool:
    """Wait until *this* command id reaches a terminal status.

    Important: do NOT treat an older command's succeeded/failed as done — that
    made search turns return immediately after the first step and freeze the dog.
    """
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        status = _latest_status_for_id(cmd_id)
        if status in ("succeeded", "failed", "rejected"):
            if settle_s > 0:
                time.sleep(settle_s)
            return status == "succeeded"
        time.sleep(0.08)
    print(f"[vision] wait timeout for id={cmd_id}", file=sys.stderr)
    return False


def wait_agent_idle(timeout_s: float = 90.0, settle_s: float = 0.12) -> bool:
    """Backward-compatible helper; prefer wait_agent_cmd with an explicit id."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if not os.path.isfile(RESULT_FILE):
            time.sleep(0.1)
            continue
        try:
            with open(RESULT_FILE, "r", encoding="utf-8") as f:
                lines = f.readlines()
            if not lines:
                time.sleep(0.1)
                continue
            try:
                obj = json.loads(lines[-1])
            except json.JSONDecodeError:
                time.sleep(0.1)
                continue
            status = str(obj.get("status", ""))
            if status in ("succeeded", "failed", "rejected"):
                if settle_s > 0:
                    time.sleep(settle_s)
                return status == "succeeded"
            if status == "ok" and obj.get("skill") == "idle":
                return True
        except OSError:
            pass
        time.sleep(0.08)
    return False


def save_vis(vis, search_idx: int) -> str:
    os.makedirs(VIS_DIR, exist_ok=True)
    step_path = os.path.join(VIS_DIR, f"{search_idx:02d}.jpg")
    cv2.imwrite(VIS_OUT, vis)
    cv2.imwrite(step_path, vis)
    return step_path


def write_state(obj: dict) -> None:
    with open(STATE_OUT, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _start_bridge_sync(remote_path: str) -> tuple[str, callable]:
    """ssh tail -F 狗上的 lidar bridge → 本地独立文件，返回 (本地路径, stop)。

    双开模式下 PC 本地 /tmp/go2_lidar_bridge.json 被仿真 agent 覆盖，
    find_and_go 必须读真机（狗上）的 SLAM 位姿。
    """
    import shlex
    import threading

    host = os.environ.get("GO2_JETSON_HOST", "192.168.1.101")
    user = os.environ.get("GO2_JETSON_USER", "unitree")
    local_path = "/tmp/go2_lidar_bridge_real.json"
    try:
        os.remove(local_path)
    except OSError:
        pass

    cmd = [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=5",
        "-o", "StrictHostKeyChecking=accept-new",
        f"{user}@{host}",
        f"tail -n0 -F {shlex.quote(remote_path)}",
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=open(local_path, "wb"),
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
    )

    def stop():
        try:
            proc.terminate()
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    # 等第一帧 bridge 到达（最多 3s），避免 approach 读到空文件
    t0 = time.time()
    while time.time() - t0 < 3.0:
        if os.path.isfile(local_path) and os.path.getsize(local_path) > 0:
            break
        time.sleep(0.1)
    print(f"[vision] bridge sync {user}@{host}:{remote_path} → {local_path}")
    return local_path, stop


def yaw_cmd(yaw_delta: float, yaw_rate: float) -> dict:
    """Body yaw (rad, +CCW) → wtw closed-loop yaw_deg (+ wz hint + safety timeout)."""
    rate = max(0.15, abs(yaw_rate))
    wz = rate if yaw_delta >= 0 else -rate
    yaw_deg = yaw_delta * 180.0 / math.pi
    # Safety timeout only; IMU yaw_deg stop is authoritative on the agent side.
    dur = max(3.0, abs(yaw_delta) / rate + 2.5)
    return {
        "skill": "wtw",
        "vx": 0.0,
        "dx": 0.0,
        "wz": wz,
        "yaw_deg": yaw_deg,
        "duration_s": dur,
    }


def run_mission(args: argparse.Namespace) -> int:
    weights = resolve_weights(args.weights)
    print(f"[vision] weights={weights}")
    print(f"[vision] target={args.target!r} camera={args.camera}")

    # 真机模式：bridge 文件在狗上（/tmp/go2_lidar_bridge.json），PC 本地同名文件
    # 会被仿真 agent 污染（yaw=0 / hits=[]）。这里用 ssh tail -F 把狗上的 bridge
    # 同步到本地独立路径，确保 approach 用的是真机 SLAM 位姿。
    bridge_sync_stop = None
    if args.camera in ("real", "inner", "go2"):
        args.lidar_bridge, bridge_sync_stop = _start_bridge_sync(args.lidar_bridge)

    cam_kwargs = {}
    if args.camera == "image":
        cam_kwargs["path"] = args.image
    elif args.camera in ("sim", "file", "jpeg"):
        cam_kwargs["path"] = args.cam_file
    elif args.camera in ("real", "inner", "go2"):
        iface = args.iface or os.environ.get("GO2_NET_IFACE", "") or local_dog_iface()
        cam_kwargs["domain_id"] = args.domain_id
        cam_kwargs["interface"] = iface
        print(f"[vision] real camera iface={iface or '(jetson ssh)'} host={os.environ.get('GO2_JETSON_HOST', '')}")

    camera = make_camera(args.camera, **cam_kwargs)
    blur_gate = AdaptiveBlurThreshold(
        initial_threshold=args.blur_threshold,
        update_interval=args.blur_update_interval,
    )
    detector = make_detector(weights, classes=[args.target], conf=args.conf)
    last_clear = None
    found = None
    step = float(args.search_yaw_step)
    search_deadline = time.time() + args.search_timeout_s
    K = None
    none_since = time.time()
    got_frame = False
    search_idx = 0
    need_fresh = True

    try:
        while time.time() < search_deadline:
            if need_fresh:
                dropped = camera.discard_queued()
                if dropped:
                    print(f"[vision] dropped {dropped} stale camera frames", flush=True)
                need_fresh = False
            try:
                frame = camera.read()
            except RuntimeError as e:
                print(f"[vision] camera error: {e}", file=sys.stderr)
                return 1
            if frame is None:
                if not got_frame and time.time() - none_since > 3.0:
                    print(
                        "[vision] 3s 无相机帧。有线请确认电脑 192.168.123.99、Jetson SSH、go2_cam_dump。",
                        file=sys.stderr,
                    )
                    return 1
                time.sleep(0.05)
                continue
            got_frame = True
            none_since = time.time()

            thr = blur_gate.threshold
            lap, is_blur = detect_blur(frame, thr)
            upd = blur_gate.observe(lap)
            if upd is not None:
                print(
                    f"[BlurGate] {upd.previous_threshold:.1f} → {upd.threshold:.1f} "
                    f"(q={upd.lower_quantile:.1f}, n={upd.sample_count})"
                )
            if is_blur:
                # After a turn the frame is often blurry; wait for a sharp one
                # instead of reusing a stale clear frame from the previous heading.
                time.sleep(0.05)
                continue
            last_clear = frame.copy()

            if K is None:
                K = CameraIntrinsics(frame.shape[1], frame.shape[0], fovy_deg=args.fovy)
                if step <= 0.0:
                    # A bit more than half the horizontal FOV: adjacent views still overlap.
                    step = K.hfov_rad * float(args.search_fov_frac)
                print(
                    f"[vision] hfov={math.degrees(K.hfov_rad):.1f}deg "
                    f"search_step={math.degrees(step):.1f}deg "
                    f"(frac={args.search_fov_frac})"
                )

            # Overlap: snap a still frame → start next heading turn immediately →
            # YOLO this frame while the dog turns. Faster than detect-then-turn.
            # Must wait on *this* turn's cmd id (not a stale succeeded from earlier).
            pending_turn = 0.0
            turn_id = ""
            # 第一轮先看当前视野（不转体）：目标若在正前方，直接省掉一次 turn。
            if args.search_turn and not args.detect_only and search_idx > 0:
                turn = yaw_cmd(step, args.yaw_rate)
                turn_id = send_agent_json(turn)
                pending_turn = step
                print(
                    f"[vision] search turn#{search_idx} "
                    f"yaw_deg={turn['yaw_deg']:+.1f} id={turn_id} (overlap YOLO)"
                )

            t_inf = time.perf_counter()
            dets = detector.detect(frame, target=args.target)
            inf_ms = (time.perf_counter() - t_inf) * 1000.0
            print(
                f"[vision] search#{search_idx} infer_ms={inf_ms:.0f} "
                f"dets={len(dets)} pending_turn={pending_turn:.2f}rad"
            )

            if turn_id:
                turn_timeout = max(5.0, abs(step) / max(0.15, args.yaw_rate) + 5.0)
                ok = wait_agent_cmd(turn_id, timeout_s=turn_timeout)
                if not ok:
                    print(
                        f"[vision] search turn#{search_idx} incomplete; keep searching",
                        file=sys.stderr,
                    )

            if dets:
                best = dets[0]
                capture_bearing = K.bearing_from_norm_x(best.xyn[0])
                # Frame was taken before the overlapped CCW turn (+pending_turn).
                # After the turn, the same object sits further to the right of center.
                bearing = capture_bearing + pending_turn
                found = (best, bearing)
                vis = draw_detections(frame, dets[:3], bearing_rad=capture_bearing)
                step_vis = save_vis(vis, search_idx)
                write_state(
                    {
                        "status": "found",
                        "target": args.target,
                        "confidence": best.confidence,
                        "xyn": list(best.xyn),
                        "whn": list(best.whn),
                        "bearing_rad": bearing,
                        "bearing_deg": bearing * 180.0 / math.pi,
                        "capture_bearing_rad": capture_bearing,
                        "overlapped_turn_rad": pending_turn,
                        "search_idx": search_idx,
                        "vis": VIS_OUT,
                        "vis_step": step_vis,
                    }
                )
                print(
                    f"[vision] FOUND {best.label} conf={best.confidence:.2f} "
                    f"capture={capture_bearing * 180 / math.pi:+.1f}deg "
                    f"after_turn={bearing * 180 / math.pi:+.1f}deg → {VIS_OUT}"
                )
                break

            vis = draw_detections(frame, [], None)
            step_vis = save_vis(vis, search_idx)
            write_state(
                {
                    "status": "searching",
                    "target": args.target,
                    "search_idx": search_idx,
                    "vis": VIS_OUT,
                    "vis_step": step_vis,
                }
            )

            if not args.search_turn or args.detect_only:
                time.sleep(args.loop_dt)
                continue

            # After the overlapped turn: drop pipe-backed frames, then next loop
            # reads a live sharp frame at the new heading.
            time.sleep(max(0.12, args.post_turn_settle_s))
            need_fresh = True
            search_idx += 1
    finally:
        try:
            camera.close()
        except Exception:
            pass
        if bridge_sync_stop is not None:
            try:
                bridge_sync_stop()
            except Exception:
                pass

    if found is None:
        write_state({"status": "not_found", "target": args.target, "search_idx": search_idx})
        print("[vision] not found within search window")
        return 2

    if args.detect_only:
        print("[vision] detect-only mode; not sending locomotion")
        return 0

    best, bearing = found
    bridge = load_bridge(args.lidar_bridge, max_age_s=args.lidar_max_age)
    goal = pick_approach_goal(
        bearing,
        bridge,
        standoff=args.standoff,
        min_dx=args.min_dx,
        max_dx=args.max_dx,
        fallback_dx=args.fallback_dx,
    )
    write_state(
        {
            "status": "approach",
            "target": args.target,
            "bearing_rad": bearing,
            "yaw_delta": goal.yaw_delta,
            "dx": goal.dx,
            "goal_xy": [goal.goal_x, goal.goal_y],
            "hit_dist": goal.hit_dist,
            "reason": goal.reason,
            "bridge": None
            if bridge is None
            else {
                "x": bridge.x,
                "y": bridge.y,
                "yaw": bridge.yaw,
                "n_hits": len(bridge.hits),
                "lidar_valid": bridge.lidar_valid,
            },
        }
    )
    print(
        f"[vision] approach yaw_delta={goal.yaw_delta:+.3f}rad "
        f"dx={goal.dx:.2f}m ({goal.reason})"
    )

    steps = []
    if abs(goal.yaw_delta) > args.yaw_deadband:
        steps.append(yaw_cmd(goal.yaw_delta, args.yaw_rate))
    if goal.dx >= args.min_dx * 0.5:
        steps.append({"skill": "wtw", "dx": goal.dx, "vx": args.vx})

    if not steps:
        print("[vision] goal too close; nothing to send")
        return 0

    last_id = ""
    for s in steps:
        s["id"] = next_cmd_id("approach")
        last_id = s["id"]
    if len(steps) == 1:
        send_agent_json(steps[0])
    else:
        # Sequence parser keeps per-step ids from each object.
        line = json.dumps({"mode": "sequence", "steps": steps}, ensure_ascii=False)
        subprocess.run(["bash", str(CMD_SCRIPT), line], check=True, cwd=str(ROOT))
    print(f"[vision] sent agent steps: {steps}")
    wait_agent_cmd(
        last_id,
        timeout_s=max(30.0, goal.dx / max(0.1, args.vx) + 20.0),
    )
    print("[vision] done")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Go2 find-and-go vision mission")
    p.add_argument("--target", required=True, help="open-vocab class, e.g. chair")
    p.add_argument(
        "--camera",
        default="sim",
        choices=["sim", "file", "jpeg", "real", "inner", "go2", "image"],
    )
    p.add_argument("--image", default="", help="still image when --camera image")
    p.add_argument("--cam-file", default="/tmp/go2_cam_rgb.jpg")
    p.add_argument("--iface", default="")
    p.add_argument("--domain-id", type=int, default=0)
    p.add_argument("--weights", default=None)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--fovy", type=float, default=62.0)
    p.add_argument("--blur-threshold", type=float, default=150.0)
    p.add_argument("--blur-update-interval", type=float, default=2.0)
    p.add_argument("--search-timeout-s", type=float, default=48.0)
    p.add_argument("--search-turn", action="store_true", default=True)
    p.add_argument("--no-search-turn", action="store_false", dest="search_turn")
    p.add_argument(
        "--search-yaw-step",
        type=float,
        default=0.0,
        help="rad per search step; 0 = auto from ~0.55 * horizontal FOV",
    )
    p.add_argument(
        "--search-fov-frac",
        type=float,
        default=0.55,
        help="auto step = hfov * this (half FOV plus a little)",
    )
    p.add_argument("--yaw-rate", type=float, default=0.55, help="rad/s hint for wtw wz")
    p.add_argument("--post-turn-settle-s", type=float, default=0.25)
    p.add_argument("--detect-only", action="store_true")
    p.add_argument("--loop-dt", type=float, default=0.08)
    p.add_argument("--lidar-bridge", default="/tmp/go2_lidar_bridge.json")
    p.add_argument("--lidar-max-age", type=float, default=2.5)
    p.add_argument("--standoff", type=float, default=0.55)
    p.add_argument("--min-dx", type=float, default=0.25)
    p.add_argument("--max-dx", type=float, default=3.5)
    p.add_argument("--fallback-dx", type=float, default=1.0)
    p.add_argument("--vx", type=float, default=0.35)
    p.add_argument("--yaw-deadband", type=float, default=0.05)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.camera == "image" and not args.image:
        print("--camera image requires --image PATH", file=sys.stderr)
        sys.exit(1)
    try:
        sys.exit(run_mission(args))
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)
    except RuntimeError as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)
