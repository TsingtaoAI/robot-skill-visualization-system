# 仿真键盘映射（等价宇树无线手柄）

无 USB 手柄时，**先点 MuJoCo 窗口**再按键。  
键盘 → `wireless_remote` 的实现在 **`unitree_mujoco`**；`go2_deploy` 只读手柄协议，真机/仿真同一套状态机。

配置：`~/unitree_mujoco/simulate/config.yaml`

```yaml
joystick_type: "keyboard"
```

## 键位

| 键盘 | 手柄等价 | 作用 |
|------|----------|------|
| **Enter**（点按，勿长按） | START | 启动控制线程；随后进阻尼，变软趴下是正常的 |
| **Q**（按住） | L1 | 修饰键 |
| **先按住 Q，再点 Z** | L1 + R1 | Sit |
| **先按住 Q，再点 X** | L1 + R2 | Stand |
| **先按住 Q，再点 C** | L1 + A | Ctrl（切入 RL） |
| **Q + V** | L1 + Y | Stop → 软阻尼 |
| **Q + B** | L1 + B | **僵硬锁**当前关节（钉住触发瞬间的 q；松手仍锁定） |
| **WASD** | ly / lx | Ctrl 后：前进后退 / 左右平移 |
| **J / L** | rx | Ctrl 后：转向 |
| **1 / 2** | R1 / R2（不按 Q） | Ctrl 后：切换步态（仅 `wtw` / `nav`） |
| **G** | X | **wtw**：抬头（俯仰 +）；**nav**：循环预设终点 |
| **V**（不按 Q） | Y | **wtw**：低头（俯仰 −）。`Q+V` 仍是急停，调俯仰不要按 Q |
| **B** | B | **nav**：开始/停止沿路径走 |
| **方向键** | D-pad | **nav**：机体系轻推终点 0.5m（再重建地图） |
| **A**（不按 Q） | A | **spring_jump** 手动起跳；**handstand** 提前收回；**backflip** / **backflip_double** / **jump** / **hop** / **jump_high** 再翻/再跳一次 |

Space = MuJoCo 暂停，不是 START。

## 推荐顺序

```text
Enter → Q+Z (Sit) → Q+X (Stand) → Q+C (Ctrl) → WASD / J L
导航：Ctrl 后自动终点=朝向往前 2.5m → B 开始走 → G 换预设
绿球=默认终点，青球=墙后预设
倒立：`handstand` 起来后一直维持；A（不按 Q）脚本收回
转圈：`turn` 用平坦地面；Ctrl 后自动绕圈（vx=0.3, wz=0.6）；部署 kd=2.5 + 每拍限速；WASD/JL 可覆盖
后空翻：`backflip` / `backflip_double` 用平坦地面；Ctrl 后自动翻，结束后保持；A（不按 Q）再翻
小跑：`trot` 用平坦地面；Ctrl 后约 0.5s 再 WASD/JL
行走弹跳（跳走）：`walk_jump` 用平坦地面；Ctrl 后约 0.5s 再 WASD/JL
奔跑：`run` 用 `scene_hackathon.xml`；Ctrl 后站住等 W，按住 W 立刻 warm-start 再跑（满杆约 2.0 m/s）
原地跳一次 / 原地高跳：入口已禁用（`jump` / `jump_high`）
连续小跳：`hop` 平坦地面；Q+C 后立刻小跳约 8s；A（不按 Q）重来
立定弹跳：`spring_jump` 用 `scene_spring_jump.xml`（膝 ±25）；必须 Q+X 站稳后再 Q+C
```

## 「按住 L1 时不切步态」改动在哪

文件：`go2_deploy/include/user_controller.hpp`（WTW 的 `GetInput`）

- 原来：`R1/R2.on_press` 就切 `gait_choice`（不管有没有 L1）
- 现在：仅当 **`!L1.pressed`** 时才切步态，避免 `L1+R1` Sit 时误切步态

真机会带上这一处行为变化（更合理）；键盘映射本身仍只在仿真。

## 分层：谁决定「按键 → 狗做什么」

| 层 | 文件 | 谁写 / 要不要随新动作改 |
|----|------|-------------------------|
| 按键原始数据 | `gamepad.hpp` + 仿真 `unitree_mujoco` 键盘/手柄 | 框架；一般不用动 |
| **模式切换**（Sit/Stand/Ctrl/Stop） | `robot_controller.hpp` → `UpdateStateMachine` + `state_machine.hpp` | 部署框架约定；换策略通常**不用改** |
| **策略内指令**（速度、步态、高度等） | `user_controller.hpp` 里各控制器的 `GetInput` | **导入该策略的人写/改**；换新动作通常要改这里 |
| 网络推理 | 同文件 `UserControlStep` + 模型路径 | 跟具体 checkpoint 走 |

结论：把手柄摇杆/按键**映射成策略命令**（`cmd`、`gait_choice` 等）是 **用户控制器** 的职责；Sit→Stand→Ctrl 外壳是框架已写好的。导入别的动作时，多半要改/新写对应的 `*UserController::GetInput`（以及观测、网络），不必重写整套状态机，除非你要换一套开机流程。

## 真机

```bash
bash run_real.sh wtw eth0
```

物理手柄：`L1+R1` Sit、`L1+R2` Stand、`L1+A` Ctrl、`L1+Y` 软阻尼、`L1+B` **僵硬锁**；不按 L1 时 R1/R2 切步态。  
**nav**：不按 L1 时 `X` 循环预设终点并重建地图、`B` **点按**开始/停止、方向键轻推终点。真机 `run_real.sh` 会关 `seed_static_map`；关 mcf 后无 sport 里程计时用本地里程，Ctrl 后仍自动前方 2.5m。  
**jump**：不按 L1 时 `A` 再跳一次（跳一次后站稳，不是连跳）。
**jump_high**：同 `jump` 回路的独立入口，不覆盖 `jump`。
