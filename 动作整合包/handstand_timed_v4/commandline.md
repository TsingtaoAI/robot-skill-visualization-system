# v4 命令行手册

默认工程根：`/home/dell/genesis/genesis/My_unitree_go2_gym`  
环境：`conda activate go2gym`

每次开新终端先执行：

```bash
conda activate go2gym
cd /home/dell/genesis/genesis/My_unitree_go2_gym
export LD_LIBRARY_PATH="$HOME/isaacgym/python/isaacgym/_bindings/linux-x86_64:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
```

`HOLD_S`：倒立保持秒数（在 `rise_end_s≈6s` 起立之后开始计时，到点切收回）。

---

## 1. 安装本包代码到工程（首次必做）

```bash
PKG=/home/dell/genesis/zhenghe/handstand_timed_v4
GYM=/home/dell/genesis/genesis/My_unitree_go2_gym

cp "$PKG/code/GO2_Handstand_Timed/Go2_handstand_timed.py" \
   "$GYM/legged_gym/envs/GO2_Stand/GO2_Handstand_Timed/"
cp "$PKG/code/GO2_Handstand_Timed/Go2_handstand_timed_Config.py" \
   "$GYM/legged_gym/envs/GO2_Stand/GO2_Handstand_Timed/"
cp "$PKG/code/scripts/train_handstand_timed.py" \
   "$GYM/legged_gym/scripts/"
cp "$PKG/code/scripts/eval_handstand_timed.py" \
   "$GYM/legged_gym/scripts/"
```

确认任务已注册（一般已有）：

```bash
rg "go2_handstand_timed" "$GYM/legged_gym/envs/__init__.py"
```

若缺失，参考 `notes/task_registry_snippet.txt` 与 `notes/APPLY.md`。

可选：把权重拷进 logs，方便 `--experiment_name` 加载：

```bash
mkdir -p "$GYM/logs/go2_handstand_timed_v4/Sep15_10-09-11_"
cp "$PKG/weights/model_3200.pt" "$GYM/logs/go2_handstand_timed_v4/Sep15_10-09-11_/"
cp "$PKG/weights/model_4000.pt" "$GYM/logs/go2_handstand_timed_v4/Sep15_10-09-11_/"
```

（若原 run 目录软链仍在，可跳过拷贝。）

---

## 2. Play（有界面）

推荐 `model_3200`，单环境：

```bash
CUDA_VISIBLE_DEVICES=0 HOLD_S=10 python legged_gym/scripts/play.py \
  --task=go2_handstand_timed \
  --experiment_name=go2_handstand_timed_v4 \
  --load_run=Sep15_10-09-11_ \
  --checkpoint=3200 \
  --num_envs=1
```

终局权重（更矮，一般不推荐）：

```bash
CUDA_VISIBLE_DEVICES=0 HOLD_S=10 python legged_gym/scripts/play.py \
  --task=go2_handstand_timed \
  --experiment_name=go2_handstand_timed_v4 \
  --load_run=Sep15_10-09-11_ \
  --checkpoint=4000 \
  --num_envs=1
```

或用最新检查点：

```bash
CUDA_VISIBLE_DEVICES=0 HOLD_S=10 python legged_gym/scripts/play.py \
  --task=go2_handstand_timed \
  --experiment_name=go2_handstand_timed_v4 \
  --checkpoint=-1 \
  --num_envs=1
```

---

## 3. Eval（无头批量指标）

零指令 + 定时倒立/收回，32 环境：

```bash
CUDA_VISIBLE_DEVICES=0 HOLD_S=10 python legged_gym/scripts/eval_handstand_timed.py \
  --headless \
  --num_envs=32 \
  --experiment_name=go2_handstand_timed_v4 \
  --load_run=Sep15_10-09-11_ \
  --checkpoint=3200
```

关注输出里的：

- `hold_mean_xyvel`（应接近 0）
- `net_xy_disp_hold`（v4 约数厘米）
- 高度与 `grav_x≈-1`
- 到点后 `stand_cmd` 切 1、落下站稳、`resets_total`

---

## 4. 再训练 / 微调（可选）

默认从 v3 `model_4000` 暖启动，日志写到 `logs/go2_handstand_timed_v4/`：

```bash
CUDA_VISIBLE_DEVICES=1 python legged_gym/scripts/train_handstand_timed.py --headless
```

指定暖启动：

```bash
CUDA_VISIBLE_DEVICES=1 python legged_gym/scripts/train_handstand_timed.py --headless \
  --warmstart logs/go2_handstand_timed_v3/Sep14_16-59-33_/model_4000.pt
```

从零训（不推荐）：

```bash
CUDA_VISIBLE_DEVICES=1 python legged_gym/scripts/train_handstand_timed.py --headless --no_warmstart
```

tmux 示例：

```bash
tmux new -s handstand_v4
# 进入后执行上面的 conda + LD_LIBRARY_PATH + train
# 分离：Ctrl-b d
# 回来：tmux attach -t handstand_v4
```

---

## 5. TensorBoard

```bash
tensorboard --logdir /home/dell/genesis/genesis/My_unitree_go2_gym/logs/go2_handstand_timed_v4/Sep15_10-09-11_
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
/home/dell/genesis/zhenghe/handstand_timed_v4/weights/model_3200.pt
/home/dell/genesis/zhenghe/handstand_timed_v4/weights/model_4000.pt
```

若要用自定义路径加载，请把文件放到  
`logs/go2_handstand_timed_v4/<run_name>/` 下，再用 `--experiment_name` + `--load_run` + `--checkpoint`。
