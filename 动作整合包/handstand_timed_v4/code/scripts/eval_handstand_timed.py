"""Headless rollout eval for go2_handstand_timed (back-leg / 后脚立)."""
import os
import sys

import isaacgym  # noqa: F401
import torch
import numpy as np

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils import get_args, task_registry


def main():
    args = get_args()
    args.task = "go2_handstand_timed"
    args.headless = True

    env_cfg, train_cfg = task_registry.get_cfgs(name=args.task)
    env_cfg.env.num_envs = 32
    env_cfg.env.test = True
    env_cfg.noise.add_noise = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.terrain.curriculum = False
    env_cfg.commands.resampling_time = 1e6

    env, _ = task_registry.make_env(name=args.task, args=args, env_cfg=env_cfg)

    train_cfg.runner.resume = True
    if args.load_run is not None:
        train_cfg.runner.load_run = args.load_run
    if args.checkpoint is not None:
        train_cfg.runner.checkpoint = args.checkpoint
    runner, _ = task_registry.make_alg_runner(env=env, name=args.task, args=args, train_cfg=train_cfg)
    policy = runner.get_inference_policy(device=env.device)

    # Force every env to do timed recover. HOLD_S overrides inverted-hold seconds.
    hold_s = float(os.environ.get("HOLD_S", "6"))
    env.recover_prob = 1.0
    env.recover_enabled_mask[:] = True
    env.hold_duration[:] = hold_s
    env.hold_end_s[:] = float(env.cfg.cycle.rise_end_s) + hold_s
    env.episode_length_buf[:] = 0
    env.stand_command[:] = 0.0
    env.remain_time[:] = 1.0
    env.commands[:] = 0.0

    n_steps = int(env.max_episode_length)
    gravity = []
    height = []
    remain = []
    cmd = []
    xy = []
    hold_xyvel = []
    recover_xyvel = []
    hold_enter_xy = None
    hold_exit_xy = None
    recover_exit_xy = None
    start_xy = env.root_states[:, :2].clone()
    resets = 0
    obs = env.get_observations()

    for i in range(n_steps):
        with torch.no_grad():
            actions = policy(obs.detach())
        obs, _, _, dones, _ = env.step(actions.detach())
        resets += int(dones.sum().item())
        gravity.append(env.projected_gravity[:, 0].mean().item())
        height.append(env.root_states[:, 2].mean().item())
        remain.append(env.remain_time[:, 0].mean().item())
        cmd.append(env.stand_command[:, 0].mean().item())
        xy.append(torch.norm(env.root_states[:, 7:9], dim=1).mean().item())
        inverted = env.projected_gravity[:, 0] < -0.7
        recovering = env.stand_command[:, 0] > 0.5
        if inverted.any() and hold_enter_xy is None:
            hold_enter_xy = env.root_states[:, :2].clone()
        if recovering.any() and hold_exit_xy is None:
            hold_exit_xy = env.root_states[:, :2].clone()
        if inverted.any() and not recovering.any():
            hold_xyvel.append(torch.norm(env.root_states[:, 7:9], dim=1).mean().item())
        if recovering.any():
            recover_xyvel.append(torch.norm(env.root_states[:, 7:9], dim=1).mean().item())
            recover_exit_xy = env.root_states[:, :2].clone()
        if i % 50 == 0:
            t = (env.episode_length_buf.float() * env.dt).mean().item()
            g = env.projected_gravity[0].detach().cpu().numpy()
            xy_disp = torch.norm(env.root_states[:, :2] - start_xy, dim=1).mean().item()
            print(
                f"t={t:5.2f}s  remain={env.remain_time[0,0].item():.2f}  "
                f"stand_cmd={env.stand_command[0,0].item():.0f}  "
                f"grav={g[0]:+.2f},{g[1]:+.2f},{g[2]:+.2f}  "
                f"h={env.root_states[0,2].item():.3f}  "
                f"xyvel={torch.norm(env.root_states[0,7:9]).item():.3f}  "
                f"xy_disp={xy_disp:.3f}m  "
                f"alive={int((~dones.bool()).sum())}/{env.num_envs}"
            )

    def _mean_disp(a, b):
        if a is None or b is None:
            return float("nan")
        return torch.norm(b - a, dim=1).mean().item()

    print("\n=== summary ===")
    print(f"resets_total={resets}  over {n_steps} steps x {env.num_envs} envs")
    print(f"mean_height={float(np.mean(height)):.3f}  mean_xyvel={float(np.mean(xy)):.3f}")
    print(f"hold_mean_xyvel={float(np.mean(hold_xyvel)) if hold_xyvel else float('nan'):.3f} m/s")
    print(f"recover_mean_xyvel={float(np.mean(recover_xyvel)) if recover_xyvel else float('nan'):.3f} m/s")
    print(f"net_xy_disp_hold={_mean_disp(hold_enter_xy, hold_exit_xy):.3f} m")
    print(f"net_xy_disp_recover={_mean_disp(hold_exit_xy, recover_exit_xy):.3f} m")
    print(f"net_xy_disp_whole_ep={_mean_disp(start_xy, recover_exit_xy):.3f} m")
    print(f"mean_grav_x first 8s (more -1 is inverted)={float(np.mean(gravity[:400])):.3f}")
    print(f"mean_grav_x last 8s={float(np.mean(gravity[-400:])):.3f}")


if __name__ == "__main__":
    # keep extra CLI flags that get_args understands
    main()
