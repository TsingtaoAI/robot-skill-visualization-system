"""
Evaluation Script for Go2 Robot Models

Usage:
    python evaluate.py --checkpoint logs/go2_walk_xxx/
    python evaluate.py --checkpoint logs/go2_run_xxx/ --episodes 10
    python evaluate.py --checkpoint logs/go2_walk_xxx/ --video
    python evaluate.py --checkpoint logs/go2_walk_xxx/ --video videos/walk_eval.mp4
    python evaluate.py --checkpoint logs/go2_run_xxx/ --straight --video videos/run_straight.mp4
    python evaluate.py --checkpoint logs/go2_run_xxx/ --straight --distance 10 --decel-time 1.5 --stand-checkpoint logs/go2_walk_xxx/ --video videos/run_10m.mp4
    python evaluate.py --checkpoint logs/go2_run_xxx/ --cmd 2.0 0.0 0.0 --video
    python evaluate.py --checkpoint logs/go2_jump_xxx/ --video videos/jump_eval.mp4
    python evaluate.py --checkpoint logs/go2_jump_xxx/ --jumps 1 --video videos/jump_eval.mp4
"""

import argparse
import os
import pickle
import torch
import genesis as gs
from rsl_rl.runners import OnPolicyRunner
from go2_env import Go2Env


def load_cfgs(cfg_path):
    with open(cfg_path, "rb") as f:
        saved = pickle.load(f)
    if len(saved) != 5:
        raise ValueError(
            "Checkpoint cfgs.pkl is missing train_cfg. "
            "Retrain the model after upgrading to rsl-rl-lib>=5.0.0."
        )
    return saved


def load_policy_runner(env, train_cfg, log_dir, checkpoint_path):
    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)
    runner.load(checkpoint_path)
    policy = runner.get_inference_policy(device=gs.device)
    return policy


def find_latest_checkpoint_dir(logs_root, mode):
    """Find the latest logs/go2_{mode}_*/ directory."""
    if not os.path.isdir(logs_root):
        return None
    matches = sorted(d for d in os.listdir(logs_root) if d.startswith(f"go2_{mode}_"))
    if not matches:
        return None
    return os.path.join(logs_root, matches[-1])


def resolve_checkpoint_path(checkpoint_dir):
    models = [f for f in os.listdir(checkpoint_dir) if f.startswith("model_") and f.endswith(".pt")]
    if not models:
        raise FileNotFoundError(f"No model files found in {checkpoint_dir}")
    latest = sorted(models, key=lambda x: int(x.split("_")[1].split(".")[0]))[-1]
    return os.path.join(checkpoint_dir, latest)


def load_checkpoint_policy(env, checkpoint_dir):
    """Load the latest policy from a checkpoint directory."""
    _, _, _, _, train_cfg = load_cfgs(os.path.join(checkpoint_dir, "cfgs.pkl"))
    checkpoint_path = resolve_checkpoint_path(checkpoint_dir)
    return load_policy_runner(env, train_cfg, checkpoint_dir, checkpoint_path), checkpoint_path


def resolve_stand_checkpoint_dir(args, checkpoint_dir, target_jumps, target_distance, env_cfg=None):
    """Pick a walk checkpoint for standing after *run* distance evaluation.

    Jump eval/deploy is one weight only. Never load walk for jump videos.
    """
    is_jump = (env_cfg or {}).get("mode") in ("jump", "hop") or target_jumps is not None
    if is_jump:
        if args.stand_checkpoint and args.stand_checkpoint.lower() not in ("none", "off", "-"):
            print("Jump eval ignores --stand-checkpoint; only the jump weight is used.")
        return None
    if target_distance is None:
        return None
    if args.stand_checkpoint:
        if args.stand_checkpoint.lower() in ("none", "off", "-"):
            return None
        if os.path.isdir(args.stand_checkpoint):
            return args.stand_checkpoint
        raise FileNotFoundError(f"Stand checkpoint not found: {args.stand_checkpoint}")

    logs_root = "logs"
    if os.path.basename(checkpoint_dir).startswith("go2_"):
        logs_root = os.path.dirname(checkpoint_dir) or "logs"
    return find_latest_checkpoint_dir(logs_root, "walk")


# 与 go2_eval_multivel copy.py 一致的相机初始位姿
CAMERA_RES = (1280, 720)
CAMERA_POS = (1.5, -1.5, 0.8)
CAMERA_LOOKAT = (0.0, 0.0, 0.3)
CAMERA_FOV = 40
# X 轴随狗移动，Y/Z 保持世界坐标相对偏移，实现侧向跟拍
CAMERA_FOLLOW_FIXED_AXIS = (None, -1.5, 0.8)
CAMERA_FOLLOW_SMOOTHING = 0.05


def enable_headless_recording():
    """Patch Scene.build to attach an offscreen camera for video export."""
    original_build = gs.Scene.build
    cam_holder = {}

    def patched_build(self_scene, *build_args, **build_kwargs):
        cam_holder["cam"] = self_scene.add_camera(
            res=CAMERA_RES,
            pos=CAMERA_POS,
            lookat=CAMERA_LOOKAT,
            fov=CAMERA_FOV,
            GUI=False,
        )
        self_scene.eval_cam = cam_holder["cam"]
        original_build(self_scene, *build_args, **build_kwargs)

    gs.Scene.build = patched_build
    return original_build, cam_holder


def setup_follow_camera(camera, robot):
    """Make the camera track the robot while keeping a fixed relative offset."""
    camera.follow_entity(
        robot,
        fixed_axis=CAMERA_FOLLOW_FIXED_AXIS,
        smoothing=CAMERA_FOLLOW_SMOOTHING,
        fix_orientation=False,
    )


def resolve_fixed_command(args, command_cfg, env_cfg):
    """Resolve optional fixed velocity command for evaluation."""
    if args.cmd is not None:
        if len(args.cmd) != 3:
            raise ValueError("--cmd requires exactly 3 values: vx vy ang_vel")
        return tuple(args.cmd)

    if not args.straight:
        return None

    if args.straight_speed is not None:
        vx = args.straight_speed
    else:
        vx_min, vx_max = command_cfg["lin_vel_x_range"]
        vx = 0.5 * (vx_min + vx_max)

    return (vx, 0.0, 0.0)


def resolve_eval_command(args, command_cfg, env_cfg, target_jumps):
    """Resolve velocity command used during evaluation."""
    fixed = resolve_fixed_command(args, command_cfg, env_cfg)
    if fixed is not None:
        return fixed
    if target_jumps is not None and env_cfg.get("mode") in ("jump", "hop"):
        return (0.0, 0.0, 0.0)
    return None


def apply_fixed_command(env, fixed_command):
    """Override env commands so evaluation does not follow random resampling."""
    if fixed_command is None:
        return
    env.commands[:, 0] = fixed_command[0]
    env.commands[:, 1] = fixed_command[1]
    env.commands[:, 2] = fixed_command[2]


def sync_command_obs(env, fixed_command):
    """Apply fixed commands and refresh observations."""
    apply_fixed_command(env, fixed_command)
    env._update_observation()
    return env.get_observations()


class DistanceTracker:
    """Track cumulative planar travel distance, ignoring reset teleports."""

    def __init__(self):
        self.distance = 0.0
        self.last_pos = None

    def reset(self, env):
        self.distance = 0.0
        self.last_pos = env.base_pos[0, :2].clone()

    def update(self, env):
        pos = env.base_pos[0, :2]
        if self.last_pos is not None:
            step_dist = torch.norm(pos - self.last_pos).item()
            if step_dist < 1.0:
                self.distance += step_dist
        self.last_pos = pos.clone()
        return self.distance


def resolve_target_distance(args, fixed_command):
    """Use distance-based stopping when a fixed command is provided."""
    if fixed_command is None:
        return None
    if args.distance is not None:
        return args.distance
    return 10.0


def estimate_max_steps(target_distance, fixed_command, dt, settle_time=2.0, decel_time=1.5):
    """Safety cap so evaluation cannot run forever."""
    vx = abs(fixed_command[0]) if fixed_command[0] != 0 else 0.5
    expected_steps = target_distance / vx / dt
    settle_buffer = int((settle_time + decel_time + 2.0) / dt)
    return int(expected_steps * 3) + 200 + settle_buffer


def build_decel_command(initial_command, progress):
    """Linearly ramp a velocity command toward zero."""
    progress = min(1.0, max(0.0, progress))
    scale = 1.0 - progress
    return (
        initial_command[0] * scale,
        initial_command[1] * scale,
        initial_command[2] * scale,
    )


class JumpTracker:
    """Count completed in-place jumps using takeoff/landing height."""

    def __init__(self, stand_height=0.42, air_margin=0.05, min_air_time=0.06):
        self.stand_height = stand_height
        self.air_threshold = stand_height + air_margin
        self.land_threshold = stand_height + 0.02
        self.min_air_time = min_air_time
        self.jump_count = 0
        self.in_air = False
        self.air_time = 0.0

    def reset(self, env):
        self.jump_count = 0
        self.air_time = 0.0
        self.in_air = self.is_airborne(env)

    def is_airborne(self, env):
        return env.base_pos[0, 2].item() >= self.air_threshold

    def update(self, env, dt):
        height = env.base_pos[0, 2].item()

        if not self.in_air and height >= self.air_threshold:
            self.in_air = True
            self.air_time = 0.0
        elif self.in_air:
            self.air_time += dt
            if height <= self.land_threshold and self.air_time >= self.min_air_time:
                self.jump_count += 1
                self.in_air = False
                self.air_time = 0.0

        return self.jump_count


STAND_COMMAND = (0.0, 0.0, 0.0)


def is_motion_stable(env, lin_vel_tol=0.35, ang_vel_tol=0.45):
    """Check whether planar and angular motion are small."""
    lin_vel = env.base_lin_vel[0]
    ang_vel = env.base_ang_vel[0]
    return (
        torch.norm(lin_vel).item() < lin_vel_tol
        and torch.norm(ang_vel).item() < ang_vel_tol
    )


def is_landed_stable(env, jump_tracker, lin_vel_tol=0.35, ang_vel_tol=0.45):
    """Check whether the robot has landed and residual motion is small."""
    if jump_tracker.is_airborne(env):
        return False
    return is_motion_stable(env, lin_vel_tol, ang_vel_tol)


def is_holding_still(env, stand_height, height_tol=0.08, lin_vel_tol=0.2, ang_vel_tol=0.25):
    """Check whether the robot is standing in place under policy control."""
    height = env.base_pos[0, 2].item()
    lin_vel = env.base_lin_vel[0]
    ang_vel = env.base_ang_vel[0]
    height_ok = abs(height - stand_height) < height_tol
    lin_ok = (
        torch.norm(lin_vel[:2]).item() < lin_vel_tol
        and abs(lin_vel[2].item()) < lin_vel_tol
    )
    ang_ok = torch.norm(ang_vel).item() < ang_vel_tol
    return height_ok and lin_ok and ang_ok


def resolve_target_jumps(args, env_cfg):
    """Stop after N jumps for jump-mode checkpoints."""
    if args.jumps is not None:
        return args.jumps
    if env_cfg.get("mode") == "jump":
        return 1
    return None


def estimate_jump_max_steps(env, target_jumps, settle_time):
    """Safety cap: a few seconds per jump plus landing and settle time."""
    return int((target_jumps * 4.0 + settle_time + 4.0) / env.dt)


def resolve_video_paths(video_arg, checkpoint_dir, num_episodes):
    """Resolve output video paths for one or multiple episodes."""
    if video_arg is None:
        return None

    if video_arg == "auto":
        base_dir = os.path.join(checkpoint_dir, "videos")
        if num_episodes == 1:
            return [os.path.join(base_dir, "eval.mp4")]
        return [
            os.path.join(base_dir, f"eval_episode_{episode_idx + 1:02d}.mp4")
            for episode_idx in range(num_episodes)
        ]

    if num_episodes == 1:
        if video_arg.endswith(".mp4"):
            return [video_arg]
        return [os.path.join(video_arg, "eval.mp4")]

    if video_arg.endswith(".mp4"):
        stem = video_arg[:-4]
        return [f"{stem}_episode_{episode_idx + 1:02d}.mp4" for episode_idx in range(num_episodes)]

    return [
        os.path.join(video_arg, f"eval_episode_{episode_idx + 1:02d}.mp4")
        for episode_idx in range(num_episodes)
    ]


def evaluate(args):
    """Run evaluation on a trained model"""
    if os.path.isdir(args.checkpoint):
        models = [f for f in os.listdir(args.checkpoint) if f.startswith("model_") and f.endswith(".pt")]
        if not models:
            raise FileNotFoundError(f"No model files found in {args.checkpoint}")
        latest = sorted(models, key=lambda x: int(x.split("_")[1].split(".")[0]))[-1]
        checkpoint_path = os.path.join(args.checkpoint, latest)
        cfg_path = os.path.join(args.checkpoint, "cfgs.pkl")
        checkpoint_dir = args.checkpoint
    else:
        checkpoint_path = args.checkpoint
        cfg_path = os.path.join(os.path.dirname(args.checkpoint), "cfgs.pkl")
        checkpoint_dir = os.path.dirname(args.checkpoint)

    record_video = args.video is not None
    show_viewer = args.viewer and not record_video

    print(f"Loading checkpoint: {checkpoint_path}")
    if record_video:
        print("Video recording enabled (headless offscreen rendering)")

    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = load_cfgs(cfg_path)

    fixed_command = resolve_fixed_command(args, command_cfg, env_cfg)
    target_distance = resolve_target_distance(args, fixed_command)
    target_jumps = resolve_target_jumps(args, env_cfg)
    eval_command = resolve_eval_command(args, command_cfg, env_cfg, target_jumps)
    if eval_command is not None:
        print(
            f"Eval command: vx={eval_command[0]:+.2f}, "
            f"vy={eval_command[1]:+.2f}, ang_vel={eval_command[2]:+.2f}"
        )
    if target_distance is not None:
        print(f"Distance target: {target_distance:.2f} m")
    if target_jumps is not None:
        print(f"Jump target: {target_jumps}")
        print(f"Stand-still hold after jumps: {args.settle_time:.2f} s (same jump policy, no walk)")
    if target_distance is not None:
        print(
            f"Run deceleration after distance: {args.decel_time:.2f} s (run policy), "
            f"then hold {args.settle_time:.2f} s (walk policy)"
        )

    task_based_eval = target_distance is not None or target_jumps is not None
    num_episodes = 1 if task_based_eval else args.episodes
    if task_based_eval and args.episodes != 1:
        print("Task-based evaluation uses a single run; --episodes is ignored.")
    video_paths = resolve_video_paths(args.video, checkpoint_dir, num_episodes)

    gs.init(backend=gs.gpu if not args.cpu else gs.cpu, precision="32", logging_level="warning")

    original_build = None
    cam_holder = None
    if record_video:
        original_build, cam_holder = enable_headless_recording()

    print("Creating environment...")
    env = Go2Env(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=show_viewer,
    )

    record_cam = None
    if record_video:
        gs.Scene.build = original_build
        record_cam = cam_holder["cam"]
        setup_follow_camera(record_cam, env.robot)
        print(
            f"Follow camera enabled: pos={CAMERA_POS}, lookat={CAMERA_LOOKAT}, "
            f"fixed_axis={CAMERA_FOLLOW_FIXED_AXIS}"
        )

    print("Loading policy...")
    policy = load_policy_runner(env, train_cfg, checkpoint_dir, checkpoint_path)

    stand_policy = None
    stand_checkpoint_dir = resolve_stand_checkpoint_dir(
        args, checkpoint_dir, target_jumps, target_distance, env_cfg
    )
    if stand_checkpoint_dir is not None:
        try:
            stand_policy, stand_checkpoint_path = load_checkpoint_policy(env, stand_checkpoint_dir)
            print(f"Stand policy loaded: {stand_checkpoint_path}")
        except FileNotFoundError as exc:
            print(f"Warning: {exc}. Task policy will continue after task completion.")
    elif target_distance is not None:
        print("Warning: no walk checkpoint found for standing after distance.")
    elif target_jumps is not None:
        print("Jump eval uses a single jump policy (no walk).")

    print(f"\nRunning evaluation for {num_episodes} episode(s)...")
    if show_viewer:
        print("Press Ctrl+C to stop\n")
    elif record_video:
        print("Recording simulation frames...\n")

    episode_rewards = []
    episode_lengths = []
    episode_distances = []
    episode_jumps = []
    saved_videos = []
    max_steps = None
    if target_distance is not None:
        max_steps = estimate_max_steps(
            target_distance, fixed_command, env.dt, args.settle_time, args.decel_time
        )
    elif target_jumps is not None:
        max_steps = estimate_jump_max_steps(env, target_jumps, args.settle_time)
    stand_height = env_cfg["base_init_pos"][2]
    settle_steps_required = max(1, int(args.settle_time / env.dt))
    decel_steps_required = max(1, int(args.decel_time / env.dt))
    land_stable_steps_required = max(1, int(0.2 / env.dt))
    max_land_wait_steps = max(1, int(2.0 / env.dt))

    try:
        for episode in range(num_episodes):
            obs_dict = env.reset()
            if eval_command is not None:
                obs_dict = sync_command_obs(env, eval_command)
            if episode == 0:
                print(
                    f"Spawned on ground: base_z={env.base_pos[0, 2].item():.3f} m "
                    f"(cfg spawn was {env_cfg['base_init_pos'][2]:.2f} m)"
                )

            episode_reward = 0
            episode_length = 0
            video_path = video_paths[episode] if record_video else None
            distance_tracker = DistanceTracker()
            distance_tracker.reset(env)
            jump_tracker = JumpTracker(stand_height=stand_height)

            if record_video:
                os.makedirs(os.path.dirname(os.path.abspath(video_path)), exist_ok=True)
                record_cam.start_recording()

            task_complete = False
            if target_jumps is not None:
                eval_phase = "jump"
            elif target_distance is not None:
                eval_phase = "run"
            else:
                eval_phase = None
            hold_counter = 0
            decel_counter = 0
            decel_initial_command = eval_command
            land_counter = 0
            land_stable_counter = 0
            jump_tracker.reset(env)
            while True:
                if eval_phase in ("land", "hold"):
                    obs_dict = sync_command_obs(env, STAND_COMMAND)
                elif eval_phase == "decel" and decel_initial_command is not None:
                    progress = decel_counter / decel_steps_required
                    obs_dict = sync_command_obs(
                        env, build_decel_command(decel_initial_command, progress)
                    )
                elif eval_command is not None:
                    obs_dict = sync_command_obs(env, eval_command)

                if target_jumps is not None:
                    # Jump deploy is one weight. Land/hold must keep the jump policy.
                    active_policy = policy
                else:
                    active_phase = eval_phase in (None, "jump", "run", "decel")
                    active_policy = policy if active_phase else (stand_policy or policy)
                with torch.no_grad():
                    actions = active_policy(obs_dict)

                obs_dict, reward, reset, extras = env.step(actions)
                if eval_phase in ("land", "hold"):
                    obs_dict = sync_command_obs(env, STAND_COMMAND)
                elif eval_phase == "decel" and decel_initial_command is not None:
                    progress = decel_counter / decel_steps_required
                    obs_dict = sync_command_obs(
                        env, build_decel_command(decel_initial_command, progress)
                    )
                elif eval_command is not None:
                    obs_dict = sync_command_obs(env, eval_command)

                if record_video:
                    record_cam.render()

                episode_reward += reward.item()
                episode_length += 1
                traveled = distance_tracker.update(env)
                jump_count = jump_tracker.update(env, env.dt)

                if target_jumps is not None:
                    if reset.item():
                        jump_tracker.reset(env)
                        distance_tracker.last_pos = env.base_pos[0, :2].clone()
                        eval_phase = "jump"
                        hold_counter = 0
                        land_counter = 0
                        land_stable_counter = 0
                    elif eval_phase == "jump" and jump_count >= target_jumps:
                        eval_phase = "land"
                        land_counter = 0
                        land_stable_counter = 0
                        print(
                            f"Jump target reached ({jump_count}/{target_jumps}). "
                            f"Keeping jump policy for landing."
                        )
                    elif eval_phase == "land":
                        land_counter += 1
                        if is_landed_stable(env, jump_tracker):
                            land_stable_counter += 1
                        else:
                            land_stable_counter = 0
                        if (
                            land_stable_counter >= land_stable_steps_required
                            or land_counter >= max_land_wait_steps
                        ):
                            eval_phase = "hold"
                            hold_counter = 0
                            print("Landing complete. Holding stand-still pose.")
                    elif eval_phase == "hold":
                        hold_counter += 1
                        if hold_counter >= settle_steps_required:
                            task_complete = True
                            break
                    if episode_length >= max_steps:
                        print(
                            f"Warning: reached max steps ({max_steps}) "
                            f"before finishing jump task "
                            f"(jumps={jump_count}, phase={eval_phase}, "
                            f"hold={hold_counter}/{settle_steps_required})"
                        )
                        break
                elif target_distance is not None:
                    if reset.item():
                        distance_tracker.last_pos = env.base_pos[0, :2].clone()
                    if eval_phase == "run" and traveled >= target_distance:
                        eval_phase = "decel"
                        decel_counter = 0
                        decel_initial_command = eval_command
                        print(
                            f"Distance target reached ({traveled:.2f}/{target_distance:.2f} m). "
                            f"Decelerating over {args.decel_time:.2f} s with run policy."
                        )
                    elif eval_phase == "decel":
                        decel_counter += 1
                        if decel_counter >= decel_steps_required:
                            eval_phase = "land"
                            land_counter = 0
                            land_stable_counter = 0
                            print(
                                f"Deceleration complete. "
                                f"Switching to {'walk' if stand_policy else 'run'} policy for standing."
                            )
                    elif eval_phase == "land":
                        land_counter += 1
                        if is_motion_stable(env):
                            land_stable_counter += 1
                        else:
                            land_stable_counter = 0
                        if (
                            land_stable_counter >= land_stable_steps_required
                            or land_counter >= max_land_wait_steps
                        ):
                            eval_phase = "hold"
                            hold_counter = 0
                            print("Standing stable. Holding stand-still pose.")
                    elif eval_phase == "hold":
                        hold_counter += 1
                        if hold_counter >= settle_steps_required:
                            task_complete = True
                            break
                    if episode_length >= max_steps:
                        print(
                            f"Warning: reached max steps ({max_steps}) "
                            f"before finishing run task "
                            f"(distance={traveled:.2f} m, phase={eval_phase}, "
                            f"hold={hold_counter}/{settle_steps_required})"
                        )
                        break
                elif reset.item():
                    break

            traveled = distance_tracker.distance
            episode_distances.append(traveled)
            episode_jumps.append(jump_tracker.jump_count)

            if record_video:
                record_cam.stop_recording(save_to_filename=video_path, fps=args.fps)
                saved_videos.append(video_path)
                status = "completed" if task_complete else "stopped"
                jump_info = (
                    f", jumps={jump_tracker.jump_count}"
                    if target_jumps is not None
                    else ""
                )
                print(
                    f"Episode {episode + 1} ({status}): "
                    f"distance={traveled:.2f} m{jump_info}, "
                    f"steps={episode_length}, reward={episode_reward:.2f}"
                )
                print(f"  Video saved: {video_path}")
            else:
                jump_info = (
                    f", jumps={jump_tracker.jump_count}"
                    if target_jumps is not None
                    else ""
                )
                print(
                    f"Episode {episode + 1}: distance={traveled:.2f} m{jump_info}, "
                    f"steps={episode_length}, reward={episode_reward:.2f}"
                )

            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)

    except KeyboardInterrupt:
        print("\nEvaluation stopped by user")

    if episode_rewards:
        print(f"\n{'=' * 40}")
        print("Evaluation Summary")
        print(f"{'=' * 40}")
        print(f"Episodes completed: {len(episode_rewards)}")
        print(f"Average reward: {sum(episode_rewards) / len(episode_rewards):.2f}")
        print(f"Average length: {sum(episode_lengths) / len(episode_lengths):.0f}")
        if episode_distances:
            print(f"Distance traveled: {episode_distances[-1]:.2f} m")
        if episode_jumps:
            print(f"Jumps completed: {episode_jumps[-1]}")
        print(f"Max reward: {max(episode_rewards):.2f}")
        print(f"Min reward: {min(episode_rewards):.2f}")
        if saved_videos:
            print("\nSaved videos:")
            for video_path in saved_videos:
                print(f"  - {video_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained Go2 models")
    parser.add_argument("--checkpoint", "-c", type=str, required=True,
                        help="Path to checkpoint file or directory")
    parser.add_argument("--episodes", "-e", type=int, default=5,
                        help="Number of episodes to run")
    parser.add_argument("--cpu", action="store_true",
                        help="Use CPU instead of GPU")
    parser.add_argument("--viewer", action="store_true",
                        help="Show live visualization window (disabled when --video is used)")
    parser.add_argument("--video", nargs="?", const="auto", default=None,
                        help="Record evaluation video. Optional output path or directory")
    parser.add_argument("--fps", type=int, default=50,
                        help="Frames per second for saved video (default: 50)")
    parser.add_argument("--straight", action="store_true",
                        help="Run straight ahead with vy=0 and ang_vel=0")
    parser.add_argument("--straight-speed", type=float, default=None,
                        help="Forward speed for --straight (default: midpoint of training range)")
    parser.add_argument("--cmd", nargs=3, type=float, metavar=("VX", "VY", "ANG_VEL"),
                        help="Fixed velocity command: forward, lateral, yaw rate")
    parser.add_argument("--distance", type=float, default=None,
                        help="Stop after traveling this many meters (default: 10 with --straight/--cmd)")
    parser.add_argument("--jumps", type=int, default=None,
                        help="Stop after this many jumps (default: 1 for jump checkpoints)")
    parser.add_argument("--stand-checkpoint", type=str, default=None,
                        help="Walk checkpoint after run distance. Ignored for jump (jump videos use one weight)")
    parser.add_argument("--settle-time", type=float, default=2.0,
                        help="Seconds to hold stand-still after task completion before ending video")
    parser.add_argument("--decel-time", type=float, default=1.5,
                        help="Seconds to ramp run speed command to zero after reaching --distance (run policy)")
    args = parser.parse_args()

    if args.straight and args.cmd is not None:
        parser.error("Use either --straight or --cmd, not both")
    if args.jumps is not None and args.jumps <= 0:
        parser.error("--jumps must be a positive integer")
    if args.settle_time <= 0:
        parser.error("--settle-time must be positive")
    if args.decel_time <= 0:
        parser.error("--decel-time must be positive")

    evaluate(args)


if __name__ == "__main__":
    main()
