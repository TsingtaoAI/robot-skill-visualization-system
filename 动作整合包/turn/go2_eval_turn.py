import argparse
import math
import os
import pickle
from importlib import metadata

import torch

try:
    if int(metadata.version("rsl-rl-lib").split(".")[0]) < 5:
        raise ImportError
except (metadata.PackageNotFoundError, ImportError, ValueError) as e:
    raise ImportError("Please install 'rsl-rl-lib>=5.0.0'.") from e
from rsl_rl.runners import OnPolicyRunner

import genesis as gs

from go2_env import Go2Env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="go2-turning")
    parser.add_argument("--ckpt", type=int, default=100)
    parser.add_argument("--video", type=str, default="go2_turn_eval.mp4")
    parser.add_argument("--fps", type=int, default=60)
    args = parser.parse_args()

    gs.init(backend=gs.cpu)

    log_dir = f"logs/{args.exp_name}"
    with open(f"logs/{args.exp_name}/cfgs.pkl", "rb") as f:
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(f)
    reward_cfg["reward_scales"] = {}

    original_build = gs.Scene.build

    def patched_build(self_scene, *args, **kwargs):
        self_scene.record_cam = self_scene.add_camera(
            res=(1280, 720),
            pos=(2.0, 0.0, 1.6),
            lookat=(0.0, 0.0, 0.5),
            fov=40,
        )
        original_build(self_scene, *args, **kwargs)

    gs.Scene.build = patched_build

    env = Go2Env(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=False,
    )

    gs.Scene.build = original_build
    cam = env.scene.record_cam

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)
    runner.load(os.path.join(log_dir, f"model_{args.ckpt}.pt"))
    policy = runner.get_inference_policy(device=gs.device)

    obs_dict = env.reset()
    cam.follow_entity(env.robot, smoothing=0.9)
    with torch.no_grad():
        omega = command_cfg["ang_vel_range"][0]
        if abs(omega) < 1e-6:
            raise ValueError("ang_vel_range must be non-zero to record one full circle.")
        turn_seconds = 2 * math.pi / abs(omega)
        max_steps = int(turn_seconds * args.fps)
        cam.start_recording()
        for _ in range(max_steps):
            actions = policy(obs_dict)
            obs_dict, rews, dones, infos = env.step(actions)
            cam.update_following()
            cam.render()
        cam.stop_recording(save_to_filename=args.video, fps=args.fps)


if __name__ == "__main__":
    main()

"""
# evaluation
python examples/locomotion/go2_eval_turn.py -e go2-turning --ckpt 100
"""
