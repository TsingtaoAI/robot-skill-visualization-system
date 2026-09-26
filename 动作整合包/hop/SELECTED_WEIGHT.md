# 选定权重（连跳，偏真机稳定）

对比对象：同一次改奖励后训完的两条连跳（2026-08-20 16:21 开训）。

| | hop `162121` | jump `162121` |
|--|--|--|
| 权重 | **`logs/go2_hop_20260820_162121/model_299.pt`** | `logs/go2_jump_20260820_162121/model_299.pt` |
| 视频 | `videos/hop_162121.mp4` | `videos/jump_162121.mp4` |
| 动作噪声 `action std` | **1.49** | 2.07 |
| 熵 | **21.73** | 25.65 |
| 动作抖动 `action_rate` | **-0.32** | -0.65 |
| 收腿过快 `fast_retract` | **-0.05** | -0.13 |
| 俯仰翻滚 `ang_vel_xy` | **-0.11** | -0.17 |
| 偏航 `ang_vel_z` | **-0.10** | -0.17 |
| 砸地 `landing_impact` | **0** | -0.09 |
| 回合长度 | **400/400 打满** | 396/400 |
| critic `value loss` | **0.016** | 0.21 |
| 高度分 | ≈0（几乎不过腾空线） | 0.35 |

**选用 hop。** 真机 500Hz PD 最怕的是动作标准差和每拍动作跳变；hop 这两项都明显更低，收腿也更慢，不容易一开场就把腿抽空浮起来。jump 这条高度分更高，但噪声、砸地、二次起跳都更大，上真机更不稳。

旧 hop `160006` / `154035` 不要用，也不要 `--resume` 它们。

训练对齐（不要改）：`kp=20`，`kd=2.5`，`dt=0.02`，`substeps=10`（PD ~500Hz）。

---

## 评估（Genesis）

```bash
cd /home/dell/genesis/Go2-Locomotion-Hackathon-master_for_jump/Go2-Locomotion-Hackathon-master
conda activate genesis

CUDA_VISIBLE_DEVICES=0 python evaluate.py \
  --checkpoint logs/go2_hop_20260820_162121 \
  --episodes 1 \
  --video videos/hop_162121.mp4
```

不要加 `--jumps`，否则会按「跳一次」截停。

未选用的 jump 对照：

```bash
CUDA_VISIBLE_DEVICES=1 python evaluate.py \
  --checkpoint logs/go2_jump_20260820_162121 \
  --jumps 1 --episodes 1 \
  --video videos/jump_162121.mp4
```

---

## 复现训练（从零，不要 resume 旧 hop）

```bash
cd /home/dell/genesis/Go2-Locomotion-Hackathon-master_for_jump/Go2-Locomotion-Hackathon-master
conda activate genesis
CUDA_VISIBLE_DEVICES=0 python train.py --mode hop -n 4096 -i 300
```

---

## 权重路径（给后续导入 go2_deploy 用）

```
/home/dell/genesis/Go2-Locomotion-Hackathon-master_for_jump/Go2-Locomotion-Hackathon-master/logs/go2_hop_20260820_162121/model_299.pt
```

观测与现有 hackathon `jump` 相同：45 维，`ang_vel×0.25 + gravity + cmd×1.0 + dof_pos + dof_vel×0.05 + action`，关节顺序 FR/FL/RR/RL，`action_scale=0.25`，`cmd=(0,0,0)`。
导入真机时用新文件名，不要覆盖 `go2_deploy/models/jump.pt`。

已挂到 `go2_deploy` 短名 **`hop`**（旧 `jump` 未改）：

```bash
cd /home/dell/genesis/go2_deploy
bash run_sim.sh hop
bash run_real.sh hop eth0    # 网口名 ifconfig 确认
```
