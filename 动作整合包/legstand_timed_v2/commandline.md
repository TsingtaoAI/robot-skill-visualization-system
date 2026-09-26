# legstand_timed_v2 命令行手册

默认工程根：`/home/dell/genesis/genesis/My_unitree_go2_gym`  
环境：`conda activate go2gym`

每次开新终端先执行：

```bash
conda activate go2gym
cd /home/dell/genesis/genesis/My_unitree_go2_gym
export LD_LIBRARY_PATH="$HOME/isaacgym/python/isaacgym/_bindings/linux-x86_64:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
```

`HOLD_S`：倒立保持秒数（在 `rise_s≈6s` 起立之后开始计时，到点切收回）。

本包路径：

```bash
PKG=/home/dell/genesis/zhenghe（训练源码）/legstand_timed_v2
GYM=/home/dell/genesis/genesis/My_unitree_go2_gym
```

---

## 1. 安装本包代码到工程（首次必做）

```bash
mkdir -p "$GYM/legged_gym/envs/GO2_Stand/GO2_Leggedstand_Timed"
mkdir -p "$GYM/legged_gym/envs/GO2_Stand/GO2_Leggedstand_Cycle"

cp "$PKG/code/GO2_Leggedstand_Timed/"*.py \
   "$GYM/legged_gym/envs/GO2_Stand/GO2_Leggedstand_Timed/"
cp "$PKG/code/GO2_Leggedstand_Cycle/"*.py \
   "$GYM/legged_gym/envs/GO2_Stand/GO2_Leggedstand_Cycle/"
cp "$PKG/code/scripts/train_legstand_timed.py" \
   "$PKG/code/scripts/eval_legstand_timed.py" \
   "$GYM/legged_gym/scripts/"
```

确认任务已注册：

```bash
rg "go2_leggedstand_timed" "$GYM/legged_gym/envs/__init__.py"
```

若缺失，参考 `notes/task_registry_snippet.txt` 与 `notes/APPLY.md`。

把推荐权重拷进 logs，方便 `--experiment_name` 加载：

```bash
mkdir -p "$GYM/logs/go2_leggedstand_timed_v2/Sep13_21-09-30_"
cp "$PKG/weights/model_8000.pt" "$GYM/logs/go2_leggedstand_timed_v2/Sep13_21-09-30_/"
cp "$PKG/weights/model_10000.pt" "$GYM/logs/go2_leggedstand_timed_v2/Sep13_21-09-30_/"
```

（若 `weights/original_run_dir` 软链仍可用，也可直接链过去。）

---

## 2. Play（有界面）

推荐 `model_8000`，单环境：

```bash
CUDA_VISIBLE_DEVICES=0 HOLD_S=10 python legged_gym/scripts/play.py \
  --task=go2_leggedstand_timed \
  --experiment_name=go2_leggedstand_timed_v2 \
  --load_run=Sep13_21-09-30_ \
  --checkpoint=8000 \
  --num_envs=1
```

终局权重：

```bash
CUDA_VISIBLE_DEVICES=0 HOLD_S=10 python legged_gym/scripts/play.py \
  --task=go2_leggedstand_timed \
  --experiment_name=go2_leggedstand_timed_v2 \
  --load_run=Sep13_21-09-30_ \
  --checkpoint=10000 \
  --num_envs=1
```

或用最新检查点：

```bash
CUDA_VISIBLE_DEVICES=0 HOLD_S=10 python legged_gym/scripts/play.py \
  --task=go2_leggedstand_timed \
  --experiment_name=go2_leggedstand_timed_v2 \
  --checkpoint=-1 \
  --num_envs=1
```

---

## 3. Eval（无头批量指标）

零指令 + 定时倒立/收回，32 环境：

```bash
CUDA_VISIBLE_DEVICES=0 HOLD_S=10 python legged_gym/scripts/eval_legstand_timed.py \
  --headless \
  --num_envs=32 \
  --experiment_name=go2_leggedstand_timed_v2 \
  --load_run=Sep13_21-09-30_ \
  --checkpoint=8000
```

关注输出里的：

- `hold_mean_xyvel`（倒立段水平速度）
- `net_xy_disp_hold`
- 高度与 `grav_x≈+1`（前脚立）
- 到点后 `stand_cmd` 切 1、落下站稳、`resets_total`

---

## 4. 再训练 / 微调（可选）

默认从原 `go2_leggedstand` 的 `model_10600.pt` 暖启动，日志写到 `logs/go2_leggedstand_timed_v2/`：

```bash
CUDA_VISIBLE_DEVICES=1 python legged_gym/scripts/train_legstand_timed.py --headless
```

指定暖启动：

```bash
CUDA_VISIBLE_DEVICES=1 python legged_gym/scripts/train_legstand_timed.py --headless \
  --warmstart logs/go2_leggedstand/Nov16_08-33-11_/model_10600.pt
```

从零训（不推荐）：

```bash
CUDA_VISIBLE_DEVICES=1 python legged_gym/scripts/train_legstand_timed.py --headless --no_warmstart
```

tmux 示例：

```bash
tmux new -s legstand_timed_v2
# 进入后执行上面的 conda + LD_LIBRARY_PATH + train
# 分离：Ctrl-b d
# 回来：tmux attach -t legstand_timed_v2
```

---

## 5. TensorBoard

```bash
tensorboard --logdir /home/dell/genesis/genesis/My_unitree_go2_gym/logs/go2_leggedstand_timed_v2/Sep13_21-09-30_
```

或本包软链：

```bash
tensorboard --logdir "$PKG/weights/original_run_dir"
```

---

## 6. 常用环境变量

| 变量 | 含义 | 示例 |
|------|------|------|
| `HOLD_S` | 倒立保持秒数 | `10` |
| `CUDA_VISIBLE_DEVICES` | GPU | `0` 或 `1` |
| `LD_LIBRARY_PATH` | Isaac Gym + conda lib | 见文首 |

---

## 7. 本包权重绝对路径（不经 logs 时备用）

```
/home/dell/genesis/zhenghe（训练源码）/legstand_timed_v2/weights/model_8000.pt
/home/dell/genesis/zhenghe（训练源码）/legstand_timed_v2/weights/model_10000.pt
/home/dell/genesis/zhenghe（训练源码）/legstand_timed_v2/weights/policy_1.pt
```

若要用自定义路径加载，请把文件放到  
`logs/go2_leggedstand_timed_v2/<run_name>/` 下，再用 `--experiment_name` + `--load_run` + `--checkpoint`。

---

## 8. 仿真部署（已导入，备忘）

部署仓库技能名：`legstand_timed`  
配置：`go2_deploy/params/legstand_timed_config.yaml`  
权重：同目录 `models/legstand_timed.pt`（由本包 `model_8000` 导出）

```bash
bash run_sim.sh legstand_timed
```
