# Go2 前脚立定时倒立 — v2 打包

本目录是 **`go2_leggedstand_timed` v2** 的可复现快照：环境代码、依赖的 Cycle 基类、训练/评估脚本、推荐权重与命令说明。

相对原版 `go2_leggedstand`（只起立并保持），本任务多了 **剩余时间通道** `remain_norm`：倒立保持 `HOLD_S` 秒后，策略自行收回四足。

## 与部署的对应

| 项 | 值 |
|----|-----|
| 部署技能名 | `legstand_timed` |
| 导入权重 | `model_8000.pt` → `go2_deploy_.../models/legstand_timed.pt` |
| 观测维 | **49**（原 legstand 48 + remain_norm） |
| 支撑 | 前脚 FL/FR；`target_gravity=[+1,0,0]` |

## 目录结构

```
legstand_timed_v2/
├── README.md
├── commandline.md
├── SELECTED_WEIGHT.md
├── code/
│   ├── GO2_Leggedstand_Timed/
│   │   ├── Go2_legstand_timed.py
│   │   └── Go2_legstand_timed_Config.py
│   ├── GO2_Leggedstand_Cycle/          # Timed 的父类，装回工程时一并覆盖
│   │   ├── Go2_legstand_cycle.py
│   │   └── Go2_legstand_cycle_Config.py
│   └── scripts/
│       ├── train_legstand_timed.py
│       └── eval_legstand_timed.py
├── weights/
│   ├── model_8000.pt                  # ★ 推荐（已导入仿真）
│   ├── model_10000.pt
│   ├── policy_1.pt                    # Torchscrip 导出
│   └── original_run_dir -> .../logs/.../Sep13_21-09-30_
└── notes/
    ├── APPLY.md
    └── task_registry_snippet.txt
```

## 相对原 legstand 的关键改动

1. **剩余时间观测**：`obs[3] = remain_norm`（刚进入 hold 为 1，到点为 0）。
2. **相位**：起立 → 保持（`hold_s` 4–12s，play 可用 `HOLD_S` 固定）→ 收回四足（`stand_command=1`）。
3. **暖启动**：从 48 维 `go2_leggedstand` 的 `model_10600.pt` 扩列到 49 维再训。
4. **零指令时压 XY 漂移**（v2）：倒立且速度指令为 0 时抑制平移。

## 依赖与工程根目录

- Conda 环境：`go2gym`
- 工程根：`/home/dell/genesis/genesis/My_unitree_go2_gym`
- 任务名：`go2_leggedstand_timed`（需在 `legged_gym/envs/__init__.py` 注册，见 `notes/`）

把本包 `code/` 覆盖进工程后，才能用这里的权重做 play/eval。步骤见 `notes/APPLY.md`。

## 推荐权重

见 [SELECTED_WEIGHT.md](SELECTED_WEIGHT.md)：

`weights/model_8000.pt`  
原路径：`logs/go2_leggedstand_timed_v2/Sep13_21-09-30_/model_8000.pt`

## 快速命令

完整命令见 [commandline.md](commandline.md)。最短路径：

```bash
conda activate go2gym
cd /home/dell/genesis/genesis/My_unitree_go2_gym
export LD_LIBRARY_PATH="$HOME/isaacgym/python/isaacgym/_bindings/linux-x86_64:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

# 有界面 play（推荐权重；需先按 notes/APPLY.md 装回代码与权重）
CUDA_VISIBLE_DEVICES=0 HOLD_S=10 python legged_gym/scripts/play.py \
  --task=go2_leggedstand_timed \
  --experiment_name=go2_leggedstand_timed_v2 \
  --load_run=Sep13_21-09-30_ \
  --checkpoint=8000 \
  --num_envs=1
```
