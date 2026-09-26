"""Train front-leg stand with remaining-time recover (go2_leggedstand_timed).

Warm-starts from the existing 48-dim go2_leggedstand checkpoint. The new remain_norm
channel (obs[3]) and the matching privileged slot are randomly initialized.

Usage (from My_unitree_go2_gym root, conda env go2gym). v2 keeps inverted walk
and kills xy drift when command is zero; logs go to go2_leggedstand_timed_v2.

    CUDA_VISIBLE_DEVICES=1 python legged_gym/scripts/train_legstand_timed.py --headless

    python legged_gym/scripts/train_legstand_timed.py --headless \
        --warmstart logs/go2_leggedstand/Nov16_08-33-11_/model_10600.pt

    python legged_gym/scripts/train_legstand_timed.py --headless --no_warmstart

Play / export:

    python legged_gym/scripts/play.py --task=go2_leggedstand_timed
"""

import os
import sys
from pathlib import Path

import isaacgym  # noqa: F401
import torch
import torch.nn as nn

from legged_gym.envs import *  # noqa: F401,F403
from legged_gym.utils import get_args, task_registry
from legged_gym import LEGGED_GYM_ROOT_DIR


DEFAULT_WARMSTART = os.path.join(
    LEGGED_GYM_ROOT_DIR,
    "logs",
    "go2_leggedstand",
    "Nov16_08-33-11_",
    "model_10600.pt",
)


def _parse_extra(argv):
    warmstart = DEFAULT_WARMSTART
    no_warmstart = False
    cleaned = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--warmstart" and i + 1 < len(argv):
            warmstart = argv[i + 1]
            i += 2
            continue
        if a.startswith("--warmstart="):
            warmstart = a.split("=", 1)[1]
            i += 1
            continue
        if a == "--no_warmstart":
            no_warmstart = True
            i += 1
            continue
        cleaned.append(a)
        i += 1
    return cleaned, warmstart, no_warmstart


def _expand_in_weight(old_w, new_w, insert_at):
    """Copy overlapping input columns; randomly init the inserted column."""
    out_f, new_in = new_w.shape
    old_in = old_w.shape[1]
    if old_w.shape[0] != out_f:
        raise ValueError(f"out-features mismatch: {old_w.shape} vs {new_w.shape}")
    if new_in != old_in + 1:
        raise ValueError(f"expected +1 input dim, got {old_in} -> {new_in}")
    expanded = new_w.clone()
    expanded[:, :insert_at] = old_w[:, :insert_at]
    expanded[:, insert_at + 1 :] = old_w[:, insert_at:]
    nn.init.normal_(expanded[:, insert_at], mean=0.0, std=0.01)
    return expanded


def warmstart_from_legstand(runner, ckpt_path: str):
    """Load 48-dim actor / 89-dim critic into 49 / 90 networks.

    Actor insert: obs[3] = remain_norm
    Critic insert: privileged index 6 = remain_norm (after lin_vel(3)+zeros(2)+stand(1))
    """
    path = Path(ckpt_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {path}")
    print(f"[leggedstand_timed] warm-starting from {path}")
    loaded = torch.load(str(path), map_location="cpu")
    if "model_state_dict" not in loaded:
        raise KeyError(f"{path} has no model_state_dict")
    old_sd = loaded["model_state_dict"]
    new_sd = runner.alg.actor_critic.state_dict()
    copied, expanded, skipped = 0, 0, 0
    for key, new_val in new_sd.items():
        if key not in old_sd:
            print(f"[leggedstand_timed] new key kept random: {key} {tuple(new_val.shape)}")
            continue
        old_val = old_sd[key]
        if old_val.shape == new_val.shape:
            new_sd[key] = old_val.to(dtype=new_val.dtype)
            copied += 1
            continue
        if (
            old_val.ndim == 2
            and old_val.shape[0] == new_val.shape[0]
            and new_val.shape[1] == old_val.shape[1] + 1
        ):
            insert_at = None
            if key == "actor.0.weight":
                insert_at = 3
            elif key == "critic.0.weight":
                insert_at = 6
            if insert_at is None:
                print(f"[leggedstand_timed] skip unmatched 2d {key} {tuple(old_val.shape)} -> {tuple(new_val.shape)}")
                skipped += 1
                continue
            new_sd[key] = _expand_in_weight(old_val.to(dtype=new_val.dtype), new_val, insert_at)
            expanded += 1
            print(
                f"[leggedstand_timed] expanded {key} {tuple(old_val.shape)} -> {tuple(new_val.shape)} insert@{insert_at}"
            )
            continue
        print(f"[leggedstand_timed] skip {key} {tuple(old_val.shape)} vs {tuple(new_val.shape)}")
        skipped += 1
    runner.alg.actor_critic.load_state_dict(new_sd)
    runner.current_learning_iteration = 0
    print(
        f"[leggedstand_timed] warm-start done (copied={copied}, expanded={expanded}, skipped={skipped}; optimizer reset)."
    )


def train():
    cleaned, warmstart, no_warmstart = _parse_extra(sys.argv[1:])
    sys.argv = [sys.argv[0]] + cleaned + ["--task=go2_leggedstand_timed"]
    args = get_args()
    args.task = "go2_leggedstand_timed"

    env, env_cfg = task_registry.make_env(name=args.task, args=args)
    ppo_runner, train_cfg = task_registry.make_alg_runner(env=env, name=args.task, args=args)

    if not no_warmstart:
        warmstart_from_legstand(ppo_runner, warmstart)
    else:
        print("[leggedstand_timed] training from scratch (--no_warmstart).")

    ppo_runner.learn(
        num_learning_iterations=train_cfg.runner.max_iterations,
        init_at_random_ep_len=True,
    )


if __name__ == "__main__":
    train()
