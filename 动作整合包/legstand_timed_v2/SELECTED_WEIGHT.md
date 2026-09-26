# 推荐权重

## ★ 使用这个

| 项 | 值 |
|----|-----|
| 文件 | `weights/model_8000.pt` |
| 原 run | `logs/go2_leggedstand_timed_v2/Sep13_21-09-30_/model_8000.pt` |
| 迭代 | 8000 / 10000 |
| 部署 | 已导出为 `go2_deploy_.../models/legstand_timed.pt` |

**原因**：这是导入仿真 / agent 技能 `legstand_timed` 时使用的检查点；`HOLD_S=10` 的 play 命令与部署 yaml 默认 `hold_s: 10` 对齐。到点后策略自行收回四足。

## 可选

| 文件 | 说明 |
|------|------|
| `weights/model_10000.pt` | 同 run 终局；若要对比可 play，默认仍推荐 8000 |
| `weights/policy_1.pt` | Torchscrip 导出（与部署 JIT 同源备份） |

## Play 对照命令

```bash
CUDA_VISIBLE_DEVICES=0 HOLD_S=10 python legged_gym/scripts/play.py \
  --task=go2_leggedstand_timed \
  --experiment_name=go2_leggedstand_timed_v2 \
  --load_run=Sep13_21-09-30_ \
  --checkpoint=8000 \
  --num_envs=1
```
