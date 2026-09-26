# 动作源码对应表（训练 / 评估 / 部署）

本目录在 `go2-rsvis/动作整合包/`。  
部署目录（同包内）：`go2_deploy/`  
仿真开机（所有入口相同）：点 MuJoCo 窗口 → `Enter` → `Q+Z` → `Q+X` → `Q+C`


环境：`conda activate genesis`（Isaac Gym 那几条还要 `go2gym` + Isaac Gym）。

下文路径均相对 `go2-rsvis/` 仓库根目录。

---

## 总表

| 部署 | 来源 | 说明 |
|------|------|------|
| `wtw` | [LeggedGym-Ex `go2_wtw`](https://github.com/lupinjia/LeggedGym-Ex/tree/main/legged_gym/envs/go2/go2_wtw) | 原仓库，未迁入 |
| `ts` | [LeggedGym-Ex `go2_ts`](https://github.com/lupinjia/LeggedGym-Ex/tree/main/legged_gym/envs/go2/go2_ts) | 原仓库，未迁入 |
| `simple_rl` | [genesis-world `examples/locomotion`](https://github.com/Genesis-Embodied-AI/genesis-world/tree/main/examples/locomotion) | `go2_train.py` / `go2_eval.py` |
| `nav` | 行走同 `wtw`；规划无公开上游 | 见下文（本包内有规划代码） |
| `handstand` | [My_unitree_go2_gym](https://github.com/yusongmin1/My_unitree_go2_gym) | 任务 `go2_handstand` |
| `legstand` | [My_unitree_go2_gym](https://github.com/yusongmin1/My_unitree_go2_gym) | 任务 `go2_leggedstand` |
| `turn` | `动作整合包/turn/` | **本地改过** |
| `backflip` / `backflip_double` | 播放：[genesis-world `go2_backflip.py`](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/examples/locomotion/go2_backflip.py)；训练：[Genesis-backflip](https://github.com/ziyanx02/Genesis-backflip) | 权重是下载的，不是本仓库训的 |
| `trot` | [My_unitree_go2_gym](https://github.com/yusongmin1/My_unitree_go2_gym) | 任务 `go2_trot` |
| `walk_jump` | [My_unitree_go2_gym](https://github.com/yusongmin1/My_unitree_go2_gym) | 任务 `go2_jump` |
| `spring_jump` | [My_unitree_go2_gym](https://github.com/yusongmin1/My_unitree_go2_gym) | 任务 `go2_spring_jump` |
| `handstand_timed` | `动作整合包/handstand_timed_v4/` | **本地改过**（定时后脚倒立） |
| `legstand_timed` | `动作整合包/legstand_timed_v2/` | **本地改过**（定时前脚倒立） |
| `run_250` | `动作整合包/run_250/` | **本地改过** |
| `hop` | `动作整合包/hop/` | **本地改过** |
| ~~`run`~~ | 弃用 | 只保留 `run_250` |

`go2_deploy` 文档里的 [genesis_lr](https://github.com/lupinjia/genesis_lr) 与 [LeggedGym-Ex](https://github.com/lupinjia/LeggedGym-Ex) 是同一套 `go2_wtw` / `go2_ts` 代码。

---

## 原仓库（未改，不迁入）

### `wtw` / `ts`

- 仓库：https://github.com/lupinjia/LeggedGym-Ex
- `wtw`：https://github.com/lupinjia/LeggedGym-Ex/tree/main/legged_gym/envs/go2/go2_wtw
- `ts`：https://github.com/lupinjia/LeggedGym-Ex/tree/main/legged_gym/envs/go2/go2_ts
- 训练 / 评估入口：`legged_gym/scripts/train.py`、`play.py`，任务名 `go2_wtw`、`go2_ts`
- 部署：`bash run_sim.sh wtw` / `ts`（在 `go2_deploy/` 下）

### `simple_rl`

- 仓库：https://github.com/Genesis-Embodied-AI/genesis-world
- 目录：https://github.com/Genesis-Embodied-AI/genesis-world/tree/main/examples/locomotion
- 训练 `go2_train.py`，评估 `go2_eval.py`，默认实验名 `go2-walking`
- 部署：`bash run_sim.sh simple_rl`

### `nav`

行走策略就是上面的 **`wtw`**，没有单独的导航网络。  
Lidar + A* 规划在本包：`newtest/vendor/nav/go2_eval_multivel.py`、`newtest/nav/`（无对应的公开训练仓库）。  
部署：`bash run_sim.sh nav`（`models/wtw_model.pt` + A*）。

### `handstand` / `legstand` / `trot` / `walk_jump` / `spring_jump`

同一仓库：https://github.com/yusongmin1/My_unitree_go2_gym

| 部署 | 上游任务 | 训练 |
|------|----------|------|
| `handstand` | `go2_handstand` | `python legged_gym/scripts/train.py --task=go2_handstand --headless` |
| `legstand` | `go2_leggedstand` | `python legged_gym/scripts/train.py --task=go2_leggedstand --headless` |
| `trot` | `go2_trot` | `python legged_gym/scripts/train.py --task=go2_trot --headless` |
| `walk_jump` | `go2_jump` | `python legged_gym/scripts/train.py --task=go2_jump --headless` |
| `spring_jump` | `go2_spring_jump` | `python legged_gym/scripts/train.py --task=go2_spring_jump --headless` |

评估用同目录 `play.py`，把 `train.py` 换成 `play.py` 即可。sim2sim 查看器也在该仓库的 `deploy_mujoco_viewer/`。  
部署：`bash run_sim.sh handstand|legstand|trot|walk_jump|spring_jump`。

定时倒立（`handstand_timed`、`legstand_timed`）是我们改过的，不在这张表里，见下一节。

### `backflip` / `backflip_double`

- 播放已有权重：https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/examples/locomotion/go2_backflip.py  
  `python examples/locomotion/go2_backflip.py -e single` / `-e double`  
  权重需另下：https://drive.google.com/drive/folders/1ZxBaDP4_Br0ZhriQx_8A3JIwZZLnxix4
- 进阶训练：https://github.com/ziyanx02/Genesis-backflip
- 部署：`bash run_sim.sh backflip` / `backflip_double`

---

## 本地改过的代码（本目录）

部署命令均在 `go2_deploy/` 下执行。  
下文用 `$PKG` 表示 `go2-rsvis` 仓库根目录的绝对路径（例如 `~/go2-rsvis`）。

### `turn` 绕圈走（已回档 50Hz）

- 源：`动作整合包/turn/go2_train_turn.py`、`go2_eval_turn.py`
- 部署权重：`go2_deploy/models/turn.pt`
- **新训不要写进 `go2-turning`**，脚本会拒绝覆盖；用 `go2-turning-retrain`
- 部署：`bash run_sim.sh turn`

```bash
cd "$PKG/动作整合包/turn"
conda activate genesis

python go2_train_turn.py -e go2-turning-retrain -B 4096 --max_iterations 101 --seed 1
python go2_eval_turn.py -e go2-turning-retrain --ckpt 100
```

### `handstand_timed` 定时后脚倒立

- 源：`动作整合包/handstand_timed_v4/`（环境、训练 / 评估脚本、推荐权重）
- 说明：`README.md`、`commandline.md`、`SELECTED_WEIGHT.md`
- 推荐权重：`动作整合包/handstand_timed_v4/weights/model_3200.pt`  
  → 部署：`go2_deploy/models/handstand_timed.pt`
- 任务名：`go2_handstand_timed`；装回工程的步骤见 `notes/APPLY.md`
- 上游工程：克隆 [My_unitree_go2_gym](https://github.com/yusongmin1/My_unitree_go2_gym)，按 `notes/APPLY.md` 用本包 `code/` 覆盖后再训 / play；conda 环境 `go2gym`
- 部署：`bash run_sim.sh handstand_timed`

### `legstand_timed` 定时前脚倒立

- 源：`动作整合包/legstand_timed_v2/`（环境、Cycle 依赖、训练 / 评估脚本、推荐权重）
- 说明：`README.md`、`commandline.md`、`SELECTED_WEIGHT.md`
- 推荐权重：`动作整合包/legstand_timed_v2/weights/model_8000.pt`  
  → 部署：`go2_deploy/models/legstand_timed.pt`
- 任务名：`go2_leggedstand_timed`；实验名：`go2_leggedstand_timed_v2`
- 装回工程：`notes/APPLY.md`（Timed 继承 Cycle，两套目录都要覆盖）
- 上游工程：同上，克隆 [My_unitree_go2_gym](https://github.com/yusongmin1/My_unitree_go2_gym) 后覆盖；conda 环境 `go2gym`
- 部署：`bash run_sim.sh legstand_timed`（默认 `hold_s=10`）

```bash
# 先按 动作整合包/legstand_timed_v2/commandline.md 第 1 节装回代码与权重
cd /path/to/My_unitree_go2_gym
conda activate go2gym
export LD_LIBRARY_PATH="$HOME/isaacgym/python/isaacgym/_bindings/linux-x86_64:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

CUDA_VISIBLE_DEVICES=0 HOLD_S=10 python legged_gym/scripts/play.py \
  --task=go2_leggedstand_timed \
  --experiment_name=go2_leggedstand_timed_v2 \
  --load_run=Sep13_21-09-30_ \
  --checkpoint=8000 \
  --num_envs=1
```

### `run_250` 奔跑（当前唯一奔跑入口）

- 源：`动作整合包/run_250/`
- 训练：`train.py`；评估：`evaluate.py`；环境：`go2_env.py`
- 当前权重：`动作整合包/run_250/logs/go2_run_20260820_094044/model_250.pt`  
  → 部署：`go2_deploy/models/run_250.pt`
- 部署：`bash run_sim.sh run_250`
- **`bash run_sim.sh run` 不再使用**

```bash
cd "$PKG/动作整合包/run_250"
conda activate genesis

python train.py --mode run -n 4096 -i 300
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --checkpoint logs/go2_run_20260820_094044 \
  --episodes 1 \
  --video videos/run_straight_250.mp4
```

### `hop` 连续小跳

- 源：`动作整合包/hop/`
- 权重：`动作整合包/hop/logs/go2_hop_20260820_162121/model_299.pt`  
  → 部署：`go2_deploy/models/hop.pt`
- 部署：`bash run_sim.sh hop`
- 评估**不要**加 `--jumps`（那会按跳一次截停）

```bash
cd "$PKG/动作整合包/hop"
conda activate genesis

# 从零训（不要 --resume 旧 hop）
CUDA_VISIBLE_DEVICES=0 python train.py --mode hop -n 4096 -i 300

# 评估当前权重
CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --checkpoint logs/go2_hop_20260820_162121 \
  --episodes 1 \
  --video videos/hop_162121.mp4
```
