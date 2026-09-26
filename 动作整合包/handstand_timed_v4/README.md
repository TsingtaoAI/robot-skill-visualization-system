# Go2 后脚立定时倒立 — v4 打包

本目录是 **`go2_handstand_timed` v4** 的可复现快照：环境代码、训练/评估脚本、推荐权重与命令说明。

## 版本结论（仿真）

| 指标 | v4 `model_3200`（推荐） |
|------|-------------------------|
| 零指令倒立水平速度 | ~0.001 m/s（几乎钉住） |
| 倒立段净位移 | ~4 cm |
| 倒立高度 | ~0.40 m（比 v3 矮，换静止） |
| 到点收回 | ~1 s 落下站稳，复位正常 |

折中：**几乎不动，但倒立偏矮**。要「高 + 可接受慢滑」请用 v3/v5，不要用本包。

## 目录结构

```
handstand_timed_v4/
├── README.md                 # 本文件
├── commandline.md            # 复制即用的命令行
├── SELECTED_WEIGHT.md        # 权重选择说明
├── code/
│   ├── GO2_Handstand_Timed/
│   │   ├── Go2_handstand_timed.py         # v4 环境（sticky XY 锚点）
│   │   └── Go2_handstand_timed_Config.py  # v4 奖励/训练配置
│   └── scripts/
│       ├── train_handstand_timed.py       # v4 训练入口
│       └── eval_handstand_timed.py        # 无头评估
├── weights/
│   ├── model_3200.pt         # ★ 推荐
│   ├── model_4000.pt         # 终局（更矮，不推荐）
│   └── original_run_dir -> .../logs/go2_handstand_timed_v4/Sep15_10-09-11_
└── notes/
    ├── APPLY.md              # 如何装回 My_unitree_go2_gym
    └── task_registry_snippet.txt
```

## v4 相对前代的关键改动

1. **Sticky XY 锚点**：倒立 + 零速度指令后锁定第一次 XY，直到有速度指令或收回/复位；**禁止**在慢漂时反复重锚（否则位置惩罚失效）。
2. **更强静止项**：`still_prob=0.85`，`tracking_lin_vel_zero=-6`，`xy_drift/xy_hold=-8`，`hold_xy_vel=2.5`，`support_slip=-3`，`tracking_sigma_still=0.02`。
3. **零指令不推扰**：`_push_robots` 仅在倒立且有水平速度指令时推。
4. **无** `hold_height` / `hold_low` / `_tall_gate`（那些是 v5/v6）。

## 依赖与工程根目录

- Conda 环境：`go2gym`
- 工程根：`/home/dell/genesis/genesis/My_unitree_go2_gym`
- 任务名：`go2_handstand_timed`（需已在 `legged_gym/envs/__init__.py` 注册，见 `notes/`）

把本包 `code/` 覆盖进工程后，才能用这里的权重做 play/eval（观测 49 维，与 v4 一致）。当前仓库主树可能是 v5/v6 代码，**务必按 `notes/APPLY.md` 覆盖后再测**。

## 推荐权重

见 [SELECTED_WEIGHT.md](SELECTED_WEIGHT.md)：

`weights/model_3200.pt`  
原路径：`logs/go2_handstand_timed_v4/Sep15_10-09-11_/model_3200.pt`

## 快速命令

完整命令见 [commandline.md](commandline.md)。最短路径：

```bash
conda activate go2gym
cd /home/dell/genesis/genesis/My_unitree_go2_gym
export LD_LIBRARY_PATH="$HOME/isaacgym/python/isaacgym/_bindings/linux-x86_64:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

# 有界面 play（推荐权重）
CUDA_VISIBLE_DEVICES=0 HOLD_S=10 python legged_gym/scripts/play.py \
  --task=go2_handstand_timed \
  --experiment_name=go2_handstand_timed_v4 \
  --load_run=Sep15_10-09-11_ \
  --checkpoint=3200 \
  --num_envs=1
```

也可直接指定本包权重文件（若你的 `play.py` 支持 `--checkpoint` 指向 run 目录内文件名，仍用上面方式最稳）。
