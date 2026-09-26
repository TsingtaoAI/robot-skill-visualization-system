# 把 legstand_timed_v2 代码装回 My_unitree_go2_gym

本包是**快照**，不自动改工程。当前主树 `My_unitree_go2_gym` 可能没有 `GO2_Leggedstand_Timed`（或缺注册），play/eval/train 前请按下面覆盖并确认注册。

`Go2_legstand_timed` **继承** `Go2_legstand_cycle`，因此 Cycle 目录必须一并装上。

## 覆盖目标

| 本包文件 | 工程目标路径 |
|----------|--------------|
| `code/GO2_Leggedstand_Timed/Go2_legstand_timed.py` | `legged_gym/envs/GO2_Stand/GO2_Leggedstand_Timed/Go2_legstand_timed.py` |
| `code/GO2_Leggedstand_Timed/Go2_legstand_timed_Config.py` | `legged_gym/envs/GO2_Stand/GO2_Leggedstand_Timed/Go2_legstand_timed_Config.py` |
| `code/GO2_Leggedstand_Cycle/Go2_legstand_cycle.py` | `legged_gym/envs/GO2_Stand/GO2_Leggedstand_Cycle/Go2_legstand_cycle.py` |
| `code/GO2_Leggedstand_Cycle/Go2_legstand_cycle_Config.py` | `legged_gym/envs/GO2_Stand/GO2_Leggedstand_Cycle/Go2_legstand_cycle_Config.py` |
| `code/scripts/train_legstand_timed.py` | `legged_gym/scripts/train_legstand_timed.py` |
| `code/scripts/eval_legstand_timed.py` | `legged_gym/scripts/eval_legstand_timed.py` |

一键命令见上级目录 `commandline.md` 第 1 节。

## 任务注册

见同目录 `task_registry_snippet.txt`。至少需要：

```python
from legged_gym.envs.GO2_Stand.GO2_Leggedstand_Timed.Go2_legstand_timed import Go2_legstand_timed
from legged_gym.envs.GO2_Stand.GO2_Leggedstand_Timed.Go2_legstand_timed_Config import (
    GO2Cfg_Leggedstand_Timed,
    GO2CfgPPO_Leggedstand_Timed,
)
task_registry.register(
    "go2_leggedstand_timed",
    Go2_legstand_timed,
    GO2Cfg_Leggedstand_Timed(),
    GO2CfgPPO_Leggedstand_Timed(),
)
```

（若工程里还没有 `go2_leggedstand_cycle`，把 snippet 里 Cycle 的 import + register 一并加上。）

## 自检（覆盖后）

```bash
GYM=/home/dell/genesis/genesis/My_unitree_go2_gym
rg "go2_leggedstand_timed|remain_norm|hold_s_max" \
  "$GYM/legged_gym/envs/GO2_Stand/GO2_Leggedstand_Timed" \
  "$GYM/legged_gym/envs/__init__.py"
```

应能看到任务注册、`num_single_obs = 49`、`target_gravity=[1.0, 0.0, 0.0]`。

## 训练设定备忘

- 实验名：`go2_leggedstand_timed_v2`
- 任务名：`go2_leggedstand_timed`
- `max_iterations=10000`
- 默认暖启动：`logs/go2_leggedstand/Nov16_08-33-11_/model_10600.pt`（48→49 维扩列）
- 观测：49 维（相对原 legstand 多 `remain_norm`）
- 推荐部署权重：`model_8000.pt` → `go2_deploy/.../models/legstand_timed.pt`
