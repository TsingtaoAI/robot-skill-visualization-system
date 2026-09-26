# 把 v4 代码装回 My_unitree_go2_gym

本包是**快照**，不自动改工程。仓库主树若已是 v5/v6（含 `hold_height` / `_tall_gate`），直接用 v4 权重可能行为不一致；play/eval 前请覆盖下列文件。

## 覆盖目标

| 本包文件 | 工程目标路径 |
|----------|--------------|
| `code/GO2_Handstand_Timed/Go2_handstand_timed.py` | `legged_gym/envs/GO2_Stand/GO2_Handstand_Timed/Go2_handstand_timed.py` |
| `code/GO2_Handstand_Timed/Go2_handstand_timed_Config.py` | `legged_gym/envs/GO2_Stand/GO2_Handstand_Timed/Go2_handstand_timed_Config.py` |
| `code/scripts/train_handstand_timed.py` | `legged_gym/scripts/train_handstand_timed.py` |
| `code/scripts/eval_handstand_timed.py` | `legged_gym/scripts/eval_handstand_timed.py` |

一键命令见上级目录 `commandline.md` 第 1 节。

## 任务注册（通常已有）

见同目录 `task_registry_snippet.txt`：

```python
from legged_gym.envs.GO2_Stand.GO2_Handstand_Timed.Go2_handstand_timed import Go2_handstand_timed
from legged_gym.envs.GO2_Stand.GO2_Handstand_Timed.Go2_handstand_timed_Config import (
    GO2Cfg_Handstand_Timed,
    GO2CfgPPO_Handstand_Timed,
)
task_registry.register(
    "go2_handstand_timed",
    Go2_handstand_timed,
    GO2Cfg_Handstand_Timed(),
    GO2CfgPPO_Handstand_Timed(),
)
```

## v4 自检（覆盖后）

在环境文件中应能搜到，且**搜不到** tall_gate / hold_height：

```bash
GYM=/home/dell/genesis/genesis/My_unitree_go2_gym/legged_gym/envs/GO2_Stand/GO2_Handstand_Timed
rg "_update_hold_anchor|0\.008|still_prob = 0\.85" "$GYM"
rg "_tall_gate|hold_height|hold_low" "$GYM"   # 应无匹配
```

## 训练设定备忘

- 实验名：`go2_handstand_timed_v4`
- `max_iterations=4000`，`learning_rate=2e-4`
- 默认暖启动：`logs/go2_handstand_timed_v3/Sep14_16-59-33_/model_4000.pt`
- 观测：49 维（含 `remain_time`）
