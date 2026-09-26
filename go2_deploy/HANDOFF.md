# 交接：往 go2_deploy 挨个导入新动作

新窗口任务：**先 Sim2Sim，再真机**。  
**禁止删/覆盖**现有可跑策略；每个新动作用**新名字、新文件**挂进去。

仓库：`/home/dell/genesis/go2_deploy`  
仿真：`/home/dell/unitree_mujoco`（lupinjia fork）  
训练侧参考：`/home/dell/genesis/LeggedGym-Ex`（如 `go2_ts_depth` 爬楼梯）

---

## 1. 现状（不要动这些资产）

已能跑的入口（`src/main.cpp`）：

| 命令参数 | 配置 | 模型 | 控制器类 |
|----------|------|------|----------|
| `simple_rl` | `params/simple_rl_config.yaml` | `models/Jan05_09-43-56_simple_rl_genesis.pt` | `SimpleRLController` |
| `wtw` | `params/wtw_config.yaml` | `models/wtw_model.pt` | `WTWController` |
| `ts` | `params/ts_config.yaml` | `models/policy_ts_gs.pt` | `TSController` |
| `nav` | `params/nav_config.yaml` | `models/wtw_model.pt`（行走，不覆盖） | `NavController` |
| `handstand` | `params/handstand_config.yaml` | `models/handstand.pt` | `HandstandController` |
| `legstand` | `params/legstand_config.yaml` | `models/legstand.pt` | `LegstandController` |
| `legstand_timed` | `params/legstand_timed_config.yaml` | `models/legstand_timed.pt` | `LegstandTimedController` |
| `handstand_timed` | `params/handstand_timed_config.yaml` | `models/handstand_timed.pt` | `HandstandTimedController` |
| `turn` | `params/turn_config.yaml` | `models/turn.pt` | `TurnController` |
| `backflip` | `params/backflip_config.yaml` | `models/backflip.pt` | `BackflipController` |
| `backflip_double` | `params/backflip_double_config.yaml` | `models/backflip_double.pt` | `BackflipDoubleController` |
| `trot` | `params/trot_config.yaml` | `models/trot.pt` | `TrotController` |
| `walk_jump` | `params/walk_jump_config.yaml` | `models/walk_jump.pt` | `WalkJumpController` |
| `spring_jump` | `params/spring_jump_config.yaml` | `models/spring_jump.pt` | `SpringJumpController` |
| `run` | `params/run_config.yaml` | `models/run.pt` | `RunController` |
| `run_250` | `params/run_250_config.yaml` | `models/run_250.pt` | `Run250Controller` |
| `hop` | `params/hop_config.yaml` | `models/hop.pt` | `HopController` |
| `jump_high` | `params/jump_high_config.yaml` | `models/jump_high.pt` | `JumpHighController` |

启动（仿真 / 真机）：

```bash
cd /home/dell/genesis/go2_deploy
bash run_sim.sh wtw          # 或 ts / simple_rl / nav / handstand / legstand / legstand_timed / handstand_timed / turn / backflip / backflip_double / trot / walk_jump / spring_jump / run / run_250 / hop / jump_high / agent
bash run_real.sh wtw eth0    # 网口名 ifconfig 确认
```

仿真环境：

- MuJoCo **必须 3.2.7**：`export LD_LIBRARY_PATH=$HOME/local/mujoco-3.2.7/lib:$LD_LIBRARY_PATH`
- 仿真二进制：`~/unitree_mujoco/simulate/build/unitree_mujoco`
- 无 USB 手柄：键盘映射见 [`KEYBOARD.md`](KEYBOARD.md)（实现在 unitree_mujoco，不是真机逻辑）

开机流程（仿真键盘 / 真机手柄同一套状态机）：

```text
START → Sit → Stand → Ctrl → 摇杆走路 → Stop
仿真：Enter → Q+Z → Q+X → Q+C → WASD
真机：START → L1+R1 → L1+R2 → L1+A → 摇杆
急停：L1+Y 软阻尼；僵硬锁：L1+B（钉住当前 q）
```

---

## 2. 分层：谁负责「按键 → 行为」

| 层 | 位置 | 导入新动作时 |
|----|------|----------------|
| 键盘/手柄原始数据 | `include/gamepad.hpp`；仿真 `unitree_mujoco` | 一般**不改** |
| 模式外壳 Sit/Stand/Ctrl/Stop | `include/robot_controller.hpp` `UpdateStateMachine` + `state_machine.hpp` | **不改**（除非换开机流程） |
| **策略内指令**（速度、步态、高度、观测） | `include/user_controller.hpp` 各 `*Controller::GetInput` / `Calculate` | **每个新动作新写一类** |
| 超参 / 模型文件名 | `params/*_config.yaml` + `include/param/cfg.hpp` | **新 yaml + 新 Cfg 类** |
| JIT 权重 | `models/*.pt` | **新文件，勿覆盖旧 .pt** |

已有小改动（真机会带上，更合理）：WTW `GetInput` 里 **按住 L1 时不切步态**  
→ `include/user_controller.hpp` 约 351–360 行。不要回退。

---

## 3. 导入原则（新窗口必须遵守）

1. **挨个导入**：一次只加一个动作（例如先 `ts_depth` / 爬楼梯），Sim 过了再真机，再考虑下一个。  
2. **只增不删**：不改现有 `wtw`/`ts`/`simple_rl` 的 yaml、pt、类名。  
3. **新名字贯穿全链路**：命令参数、yaml、pt、Cfg 类、Controller 类都用同一短名，例如 `ts_depth`。  
4. **观测必须与训练一致**：`num_obs` / `frame_stack` / 缩放 / 关节顺序 / `use_genesis`，对不上会炸或瞎走。  
5. **先仿真后真机**：`run_sim.sh <新名>` 走完 Sit→Stand→Ctrl 再 `run_real.sh`。

---

## 4. 加一个新动作的文件清单（复制模板，不要改旧文件）

假设新短名为 `foo`（请换成真实名，如 `ts_depth`）：

| 步骤 | 做什么 | 建议路径 |
|------|--------|----------|
| A | 从 LeggedGym-Ex `play.py --export`（或现有 exporter）导出 JIT | **新文件** `models/foo.pt`（或带日期的新名） |
| B | 复制最接近的 yaml 再改 | **新文件** `params/foo_config.yaml`（`policy_name` 指向 A） |
| C | 在 `cfg.hpp` **追加** `class FooCfg` | 不要改 `WTWCfg`/`TSCfg`/`SimpleRLCfg` 语义 |
| D | 在 `user_controller.hpp` **追加** `class FooController : public BasicUserController` | 可复制最像的现有类再改 `GetInput`/`Calculate`；**不要改** SimpleRL/WTW/TS 三类 |
| E | `src/main.cpp` 增加 `else if (argv[1] == "foo")` | 保留原有三个分支 |
| F | `run_sim.sh` / `run_real.sh` 的 `case` 加上 `foo` | 保留 `wtw\|ts\|simple_rl` |
| G | 编译：`cd build && cmake --build . -j` | 仍是同一个 `go2_deploy` 二进制 |

**不要**把新逻辑塞进现有 `TSController` 里用 if 切换来「节省文件」——那会搞乱已能量产的 `ts`。

若观测/网络结构和某个现有类**完全一样**，也至少：新 yaml + 新 pt + main 新分支；类可以薄封装转发，但配置和权重必须是新文件。

---

## 5. 新窗口建议的第一枪

训练侧已有爬楼梯相关记录（`LeggedGym-Ex/read.md`）：

```text
task: go2_ts_depth
load_run: Aug15_19-50-09_
ckpt: 10000
```

导出入口：`LeggedGym-Ex/legged_gym/scripts/play.py` → `export_policy()`（depth 用 `PolicyExporterDepth`）。

部署侧：**现有 `ts` 是 teacher-student 无 depth 的 `policy_ts_gs.pt`，不要覆盖它。**  
新动作应叫独立名（建议 `ts_depth`），并核对该任务的 obs 是否含深度/高度图——若有，C++ 侧还要接仿真/真机深度源（`unitree_mujoco` 已有 depth DDS），这是比「再拷一个 TSController」更大的工作，导入前先确认 obs 布局。

若第一枪其实是「同结构、换权重」的平地策略：按第 4 节最小集（新 yaml + 新 pt + 新分支）即可。

---

## 5b. 已导入：`nav`（newtest Lidar + A*，行走仍是 wtw）

只增不删。行走权重继续用 `models/wtw_model.pt`，新文件：

- `params/nav_config.yaml`、`include/nav_planner.hpp`、`include/nav_sensors.hpp`、`NavController`
- 仿真：本仓库 `scenes/scene_nav.xml`（newtest 走廊 + 绿/青目标球）+ `rt/utlidar/cloud` 2D Lidar

**终点如何建图（与 newtest 同一套逻辑）：**  
newtest 里地图不是「先有一张全局图再点终点」，而是：给定终点后，用 **机器人当前位置 + 终点** 做 AABB，外扩 `plan_expand`，再保证不小于 `min_map_size`，并至少覆盖机器人周围一个 `lidar_range`。栅格里未知格可走；Lidar 命中涂占据、射线涂空闲；A* 每隔 `replan_interval` 步重规划。仿真无 Lidar 时用 yaml 里与 `scene_nav.xml` 对齐的墙/柱做静态种子。

Sim：`bash run_sim.sh nav` → Sit→Stand→Ctrl → **自动终点 = 朝向往前 2.5m** → **B 开始**；**G** 循环预设。  
真机：`bash run_real.sh nav eth0` 会自动把 `seed_static_map` 关掉（yaml 可保持 true 给仿真）。雷达用 `rt/utlidar/cloud`。关 mcf 后 `rt/sportmodestate` 常停发 → `NavController` 用 cmd+IMU 本地里程，Ctrl 时仍设朝向前 2.5m 终点。

---

## 5c. 已导入：combo 里的三个独立技能（不整段 combo）

来源是 `go2_eval_combo_gym_policy.py` 用到的 **Isaac Gym 单技能文件**，各挂一个入口，**没有**把 combo 状态机整段塞进来。

| 短名 | 动作 | 训练/评估文件 | 观测 |
|------|------|----------------|------|
| `handstand` | 后腿倒立（一直维持） | `go2_eval_handstand_gym_policy.py` + combo 的 `recovery_handstand_to_quad_joints` | 48-dim Isaac；收回不是网络，是关节插值 |
| `legstand` | 前腿倒立（只起来、不收回） | `go2_eval_legstand_gym_policy.py` | 48-dim Isaac |

combo **没有**后腿倒立的收回网络：rise/hold 用 `handstand.pt`，收回是脚本（趴下 → 低四足 → 站姿）。`handstand`：Ctrl 后一直维持倒立，**不再** 10s 自动收回；**A（不按 Q）** 仍可脚本收回。

已删除：失败的 `legstand_cycle`（抽搐）和重复入口 `gym_spring`。跳走 `walk_jump` 保留；立定弹跳 `spring_jump` 已按评估脚本重新挂上。

Sim：

```bash
bash run_sim.sh handstand
```

Sit→Stand→Ctrl 后：`handstand` 起来后一直维持倒立；**A（不按 Q）** 可脚本收回。

---

## 5d. 已导入：绕圈走 + 后空翻（只增不删）

来源是 `genesis/examples/locomotion`，各挂独立入口，**没有**改现有 yaml / pt / 类。

| 短名 | 动作 | 训练/评估文件 | 观测 |
|------|------|----------------|------|
| `turn` | 绕圈走（vx=0.3, wz=0.6，半径 0.5m） | `go2_train_turn.py` / `go2_eval_turn.py`，权重 `genesis/logs/go2-turning/model_100.pt` 导出 | 45-dim Genesis：ang+grav+cmd+dof+vel+act；`use_genesis: true` |
| `backflip` | 后空翻一次 | `go2_backflip.py -e single` + `backflip/single.pt` | 60-dim phase obs |
| `backflip_double` | 后空翻两次 | `go2_backflip.py -e double` + `backflip/double.pt` | 60-dim phase obs，episode 3s |

`turn` 与现有 `simple_rl` **观测顺序不同**（ang/grav 在 cmd 前面，lin_vel_scale=2.0），所以是新类，没有塞进 `SimpleRLController`。Ctrl 后自动给训练指令绕圈；摇杆超出死区则 WASD/JL 覆盖。

后空翻结束后保持最后关节目标；**A（不按 Q）** 再翻一次。转圈与后空翻仿真都用平坦地面 `scenes/scene_flat.xml`（同一套 Unitree 位置 PD：`q_des + kp + kd`）。

部署电机 PD 是 500Hz，训练 Genesis 大约 50Hz。后空翻训练本身 `kd=3`，所以 500Hz 还能压住。转圈训练是 `kp=20 / kd=0.5`，部署只加与 run/jump 相同的补偿：`ctrl_kd=2.5` + 每拍 `|Δaction|` 限速，**不**缩放整套 PD 去限力矩。

Sim：

```bash
bash run_sim.sh turn
bash run_sim.sh backflip
bash run_sim.sh backflip_double
```

---

## 5e. 已导入：My_unitree_go2_gym 小跑 / 跳走

未导入爬楼梯。已删除失败的 `legstand_cycle`、`gym_cycle` 以及重复入口 `gym_spring`。

| 短名 | 动作 | 训练/评估文件 | 观测 |
|------|------|----------------|------|
| `trot` | 小跑步走（含转向） | `go2_trot` / `sim2sim_GO2_trot_viewer.py` | 47×10，sin/cos 相位 + WASD |
| `walk_jump` | 行走中弹跳（跳走） | `go2_jump` / `sim2sim_GO2_jump_viewer.py` | 同结构，`cycle_time=1.5` |
| `spring_jump` | 立定弹跳（蹲下后向前跳约 0.8–1.2 m） | `go2_eval_spring_jump_gym_policy.py` | 47×10；`commands=[dist,0,jump_flag]` |

`trot` / `walk_jump`：Ctrl 后约 0.5s 热身，WASD/JL 给速度。仿真平坦地面。

`spring_jump`：Ctrl 后约 0.5s 零动作热身，约 1.1s（`jump_frame=55`）自动起跳。Sit/Stand 用 60/5，Ctrl 切回训练 PD 20/0.5。热身后可用 A（不按 Q）手动跳。仿真用 `scenes/scene_spring_jump.xml`（膝关节力矩 ±25，对齐 Genesis 评估 `TAU_LIMIT`），不要用后空翻那套 `scene_flat.xml`。真机没有 MJCF `ctrlrange`：CTRL 里按 `|τ|≤25` 比例缩小 kp/kd（12 关节，与评估 `TAU_LIMIT=25` 一致）。

Sim：

```bash
bash run_sim.sh trot
bash run_sim.sh walk_jump
bash run_sim.sh spring_jump
```

---

## 5f. 已导入：Hackathon 奔跑 / 原地跳

当前权重：run 仍是 `102126`；jump 已换成 jumptrue 的「跳一次」`151822`。旧 `160106` / 失败的 `125023` / `003801` 已备份，不要再加载。

| 短名 | 动作 | 训练/评估文件 | 观测 |
|------|------|----------------|------|
| `run` | 奔跑（WASD 才跑） | `logs/go2_run_20260819_102126/model_8298.pt` 导出 | 45-dim Genesis：ang+grav+cmd*1.0+dof+vel+act；`use_genesis: true` |
| `run_250` | 同回路新权重（停/直课 + 500Hz PD 对齐） | `logs/go2_run_20260820_094044/model_250.pt` 导出 | 与 `run` 同结构；满杆 vx=2.5，vy/wz 按原版 ±0.5 / ±1.0 |
| `jump` | 原地跳一次、落地站稳 | `Go2-Locomotion-Hackathon-master_jumptrue` 的 `logs/go2_jump_20260820_151822/model_299.pt` 导出 | 同结构；cmd=(0,0,0)，`episode_s=8` |
| `hop` | 连续小跳 | `logs/go2_hop_20260820_162121/model_299.pt` 导出 | 与 `jump` 同结构；cmd=(0,0,0)，`episode_s=8`；**不覆盖** `jump.pt` |
| `jump_high` | 原地高跳一次、落地站稳 | jumptrue `logs/go2_jump_20260820_151822/model_299.pt`（与现有 `jump` 同源，独立入口） | 同结构；cmd=(0,0,0)，`episode_s=8`；**不覆盖** `jump.pt` |

失败/旧权重备份：`models/run_20260819_003356.pt`、`models/jump_20260819_003801.pt`、`models/jump_20260819_125023.pt`、`models/jump_20260819_160106.pt`。初训还能跳的底：`jump_20260819_000945.pt`。当前 `jump.pt` 另有一份命名副本 `jump_20260820_151822.pt`。

`run` / `jump` 与现有 `turn` **命令进观测的缩放不同**：hackathon 训练用 `commands` scale=1.0，没有把 `lin_vel_scale=2.0` 乘到 cmd 上，所以是新类，没有塞进 `TurnController`。

`run`：Ctrl 后用 `stand_kp` 站着等 **W**。按下 W 后策略回路对齐 Genesis：`last_actions=0`、`clip_actions=100`、1 拍延迟。满杆 vx=2.5；松开 W **用策略减速**再站，不要立刻锁站立 PD。

`run_250`：同一套 `RunController` 回路，**新 yaml + 新 pt + 新分支**，不覆盖 `run.pt`。权重是 `go2_run_20260820_094044` 的 model_250（训练曲线峰值，未放到 std 爆炸区）。摇杆侧向/转向上限对齐这次训练：vy=0.5、wz=1.0。

`jump`：Q+C 后立刻起跳，动作从 0 起。策略管 **8s**（对齐 jumptrue `151822` episode：跳一次后站稳）；**A（不按 Q）** 再跳。cmd 固定 (0,0,0)。仿真与转圈/后空翻一样用 `scene_flat.xml`（膝 ±45.43，真机规格）。膝 ±35.55 会让摆腿走不到位。旧 `160106` 已备份，入口名仍是 `jump`。

`hop`：同一套 `JumpController` 回路的薄封装，**新 yaml + 新 pt + 新分支**，不覆盖 `jump.pt`。权重是 `go2_hop_20260820_162121` 的 model_299（连跳里噪声更低的那条）。Q+C 后立刻小跳；策略管 **8s**；**A（不按 Q）** 重来。cmd 固定 (0,0,0)。

`jump_high`：同一套 `JumpController` 回路的薄封装，**新 yaml + 新 pt + 新分支**，不覆盖 `jump.pt`。权重就是 jumptrue `151822`（与现有 `jump` 同源，未再调训练）。Q+C 后立刻高跳一次再站住；策略管 **8s**；**A（不按 Q）** 再跳。cmd 固定 (0,0,0)。仿真同样用 `scene_flat.xml`。

电机侧只补 500Hz 和训练的差别：`kd=2.5` 防抽搐；`q_des` 钉住 20ms。不要对动作限速、不要把整拍 20ms 都拿去插值。策略自己站稳前**不要**切 `stand_kp=60`。

Sim：

```bash
bash run_sim.sh run
bash run_sim.sh run_250
bash run_sim.sh hop
bash run_sim.sh jump_high
```

---

## 6. 仿真验证清单

```bash
cd /home/dell/genesis/go2_deploy
bash run_sim.sh foo
```

- MuJoCo 窗口焦点；`Enter → Q+Z → Q+X → Q+C`  
- 终端应打印 `Load policy from: .../models/foo.pt` 和 `Start!`  
- Ctrl 后 WASD 行为符合该策略（速度尺度看 yaml 的 `*_scale` / `action_scale`）  
- `Q+V` 能停；崩溃则查 obs 维数、JIT 输入 shape、关节符号（`use_genesis`）

键盘说明：[`KEYBOARD.md`](KEYBOARD.md)

---

## 7. 真机验证清单

- 同一二进制、同一 `foo` 参数；`ifconfig` 确认网口  
- `bash run_real.sh foo eth0`  
- 物理手柄：L1+R1 Sit → L1+R2 Stand → L1+A Ctrl → L1+Y 软阻尼 → L1+B **僵硬锁**  
- 牵引绳 / 空旷场地；先小速度；乱动用 L1+Y 或 L1+B

`run_real.sh` 与仿真共用 `go2_deploy`，**不要为真机另开一份会覆盖旧策略的代码。**  
真机逐步操作见 [`REAL_DEPLOY.md`](REAL_DEPLOY.md)。

---

## 8. 明确不要做的事

- 删除或改名现有 `models/*.pt`、`params/{wtw,ts,simple_rl}_config.yaml`  
- 改 Sit/Stand 状态机来「迁就」新动作  
- 把新策略观测硬塞进 `TSController`/`WTWController`  
- 用系统 `/usr/local` 的 MuJoCo 3.12 跑 `unitree_mujoco`  
- 未在仿真走通 Ctrl 就上真机  

---

## 9. 相关路径速查

```text
go2_deploy/
  src/main.cpp                 # 策略名分支
  include/user_controller.hpp  # 各策略实现（只追加）
  include/param/cfg.hpp        # 各 yaml 解析（只追加）
  include/nav_planner.hpp      # 占据栅格 + A*（终点建图）
  include/nav_sensors.hpp      # sportmodestate + utlidar/cloud
  params/nav_config.yaml
  params/*.yaml
  models/*.pt
  run_sim.sh / run_real.sh
  KEYBOARD.md                  # 仿真键盘
  HANDOFF.md                   # 本文件

unitree_mujoco/simulate/config.yaml    joystick_type: keyboard
~/local/mujoco-3.2.7/lib               LD_LIBRARY_PATH
```

---

## 10. 2026-08-18 修正

- 已删除失败入口 `turn_500hz`（500Hz 重训绕圈）。旧 `turn` / `turn.pt` 未改。
- 新增 `turn` / `backflip` / `backflip_double`：只增不删。转圈与后空翻仿真都用 `scene_flat.xml`（Unitree 位置 PD）。
- `turn` 部署侧对齐 500Hz 电机 PD：`ctrl_kd=2.5` + 每拍动作限速（同 run/jump）。不缩放 kp/kd 限力矩。
- 新增 `trot` / `walk_jump`。已删除失败的 `legstand_cycle`、`gym_cycle` 以及重复入口 `gym_spring`（跳走 `walk_jump` 保留）。
- 新增 `spring_jump`：按 `go2_eval_spring_jump_gym_policy.py` 重新挂上（47×10、预填 history、相对偏航、kp=20）。旧入口未改。
- `spring_jump` 仿真单独用 `scene_spring_jump.xml`（膝 ±25）。后空翻仍用 `scene_flat.xml`：它是 Genesis `control_dofs_position` 训的，接口与 Unitree 位置 PD 一致，所以两套仿真都能直接跑；立定跳评估是 `control_dofs_force` + clip 25，必须把部署侧膝力矩上限对齐，否则空中转太快。
- 新增 `run` / `jump`：Go2-Locomotion-Hackathon 45-dim Genesis 奔跑/原地跳。`run` 等 W 再跑（不喂零速）；`jump` 对齐评估 reset。只增不删。
- 2026-08-24：新增 `jump_high`（jumptrue `go2_jump_20260820_151822/model_299`，未再调训练）。旧 `jump` / `jump.pt` 未改。观测/开机流程与 `jump` 相同；cmd=(0,0,0)，episode 8s。
- 2026-08-20：新增 `hop`（`go2_hop_20260820_162121/model_299`）。旧 `jump` / `jump.pt` 未改。观测/开机流程与 `jump` 相同；cmd=(0,0,0)，episode 8s。
- 2026-08-20：新增 `run_250`（`go2_run_20260820_094044/model_250`）。旧 `run` / `run.pt` 未改。观测/开机流程与 `run` 相同；vy/wz 上限 0.5/1.0。
- 2026-08-21：`jump` 换成 jumptrue `go2_jump_20260820_151822/model_299`（跳一次后站稳，episode 8s）。旧 `160106` 备份为 `jump_20260819_160106.pt`。回路未改（仍是 `JumpController`）。
- 2026-08-19：run 用 `go2_run_20260819_102126`；jump 后改为 `go2_jump_20260819_160106`（落地分约 0.86，episode≈500/500）。失败的 `125023` 已备份为 `jump_20260819_125023.pt`。回路未改。
- 2026-08-19：`spring_jump` CTRL 里调用 `apply_tau_clip_pd`，12 关节 `|τ|≤25`（yaml `tau_limit`）。权重未改。真机没有 MJCF `ctrlrange`，必须软件限矩。
- 2026-08-19：`nav` 真机自动 `seed_static_map=false`（`run_real.sh` 带网口）。仿真仍用 yaml 走廊墙。不必改 yaml。
- 2026-09-14：新增 `legstand_timed`（`go2_leggedstand_timed_v2` / `Sep13_21-09-30_` ckpt 8000）。49-dim，obs[3]=remain_norm；默认 hold 10s 后策略收回。旧 `legstand` / `legstand.pt` 未改。真机未验证。
- 2026-09-16：新增 `handstand_timed`（`go2_handstand_timed_v4` / `Sep15_10-09-11_` ckpt 3200）。49-dim，obs[3]=remain_norm；默认 hold 10s 后策略收回。旧 `handstand` / `handstand.pt` 未改。仿真已挂；真机入口已挂但未测。

---

## 5g. 已导入：`legstand_timed`（定时前腿倒立）

只增不删。旧 `legstand` 仍是 48-dim、起来后一直维持。新入口用剩余时间通道，倒立 `hold_s` 秒后**策略自己收回**。

| 短名 | 动作 | 训练/评估 | 观测 |
|------|------|-----------|------|
| `legstand_timed` | 前腿倒立，倒计时后策略收回 | `go2_leggedstand_timed` / `go2_leggedstand_timed_v2` `Sep13_21-09-30_` ckpt 8000 | 49-dim Isaac：zeros + stand_command + remain_norm + ang + grav + cmd + dof + vel + act |

- 新文件：`models/legstand_timed.pt`、`params/legstand_timed_config.yaml`、`LegstandTimedCfg`、`LegstandTimedController`
- 时钟：Ctrl 后约 1.5s 热身，rise≈6s，hold 默认 10s（训练 4–12），再 recover≈8s
- agent：`duration_s` = 倒立维持秒（不是总时长）；省略则 10s。旧 `legstand` 仍排除
- 单入口：`bash run_sim.sh legstand_timed`。A（不按 Q）可提前收回
- 仿真先验证；真机入口已挂上但未测

Sim：

```bash
bash run_sim.sh legstand_timed
bash run_sim.sh agent
# bash scripts/send_agent_cmd.sh '{"skill":"legstand_timed","duration_s":10}'
```

---

## 5h. 已导入：`handstand_timed`（定时后腿倒立 v4）

只增不删。旧 `handstand` 仍是 48-dim、起来后一直维持（脚本收回）。新入口用剩余时间通道，倒立 `hold_s` 秒后**策略自己收回**。

| 短名 | 动作 | 训练/评估 | 观测 |
|------|------|-----------|------|
| `handstand_timed` | 后腿倒立，倒计时后策略收回 | `go2_handstand_timed_v4` `Sep15_10-09-11_` ckpt 3200 | 49-dim Isaac：zeros + stand_command + remain_norm + ang + grav + cmd + dof + vel + act |

- 新文件：`models/handstand_timed.pt`、`params/handstand_timed_config.yaml`、`HandstandTimedCfg`、`HandstandTimedController`
- 时钟：Ctrl 后约 1.5s 热身，rise≈6s，hold 默认 10s（训练 4–12），再 recover≈8s
- agent：`duration_s` = 倒立维持秒（不是总时长）；省略则 10s。旧 `handstand` 仍排除
- 单入口：`bash run_sim.sh handstand_timed`。A（不按 Q）可提前收回
- 仿真先验证；真机入口已挂上但未测

Sim：

```bash
bash run_sim.sh handstand_timed
bash run_sim.sh agent
# bash scripts/send_agent_cmd.sh '{"skill":"handstand_timed","duration_s":10}'
```

