# 真机导入步骤（Dell 本机 `go2_deploy`）

按**这台 Dell 电脑已经编好的** `/home/dell/genesis/go2_deploy` 来做：网线直连机器狗，在电脑上跑策略，手柄对着狗按。

- **不要**把程序复制到狗身上的 Jetson 再跑。
- **不要**另开一份会覆盖 `models/*.pt` / 现有 yaml 的代码。
- **不要**同时开仿真 `run_sim.sh`。
- 同一套二进制、yaml、权重；真机只是多传网口名。

相关：[`commandline`](commandline)（各动作按键）、[`KEYBOARD.md`](KEYBOARD.md)（仿真键位）、[`HANDOFF.md`](HANDOFF.md)（导入开发约定）。

---

## 0. 安全（先做这些再插网线）

- 空旷平整场地，周围不要有人和障碍。
- **牵引绳**套在机身提手上，一人专门拉绳。
- 另一人管电脑和手柄；急停约定好：
  - **L1+Y**：软阻尼急停（按住 L1 再按 Y）——日常首选。
  - **L1+B**：僵硬锁当前关节（钉住按下瞬间的角度）——需要「定住」时用；解锁继续跑需再走 `L1+R1` Sit。
- 电量充足；不要在湿滑地面。
- **一次只跑一个动作**。第一次只跑走路 `wtw`，不要一上来空翻 / 跳 / 倒立 / 奔跑。
- 软件急停依赖：本机进程还在跑 + 手柄已配对到狗（从 `LowState` 读摇杆）。进程卡死或手柄断连时，软件键无效——靠牵引绳和拔电/硬件手段。

---

## 1. 电脑和狗怎么连

### 1.1 一条网线、电脑暂时断外网（推荐）

**可以。** 只有一条网线时：电脑先断公司/外网，再用这根线直连狗。导入策略不需要外网。

这台 Dell 常见有线口：

| 网口名 | 平时 | 接狗时 |
|--------|------|--------|
| `enp0s31f6` | 公司网（例如 `10.161.x.x`） | **不要**拿来接狗，除非你已拔掉公司网线、整口改成狗网段 |
| `enp2s0` | 常空闲 | **推荐**：公司网保持不动或拔掉；用这口 + 唯一网线接狗 |

推荐流程：

1. （可选）拔掉接公司交换机的网线 → 电脑暂时没外网，正常。
2. 唯一网线：电脑 **`enp2s0`** ↔ 狗**屁股后面的网口**（不是充电口）。
3. 给 **`enp2s0`** 设静态 IP（见下），不要动 `enp0s31f6` 的公司配置（若已拔线可不管）。
4. 导入结束后：拔狗线；若要上网，把公司网线插回 `enp0s31f6`（或原来的口）。

没有第二网口时：把唯一网线从公司口改插到狗上，并把**当前这个口**改成 `192.168.123.99/24`；用完再改回 DHCP/公司网。

没有内置口时用 USB 转网口：插上后 `ip -br link` 里多出来的 `enx...` 就是接狗口。

### 1.2 狗开机

1. 长按狗身电源，等到灯稳定、能站起来（出厂运动模式）。
2. 宇树**无线手柄要已经配对到狗上**（手柄跟狗通信，不是跟电脑）。`go2_deploy` 是从狗的 `LowState.wireless_remote` 里读摇杆的。
3. 手机 App 可以先用 Wi‑Fi/其他方式确认狗正常；**电脑已断公司网时 App 可能连不上电脑侧**，没关系。开始 `run_real.sh` 后**不要用 App 发走路指令**，会和底层抢控制。

### 1.3 电脑设静态 IP（必须）

狗内部网段是 `192.168.123.x`，**接狗的那个网口**必须手动进这个网：

| 设备 | IP |
|------|-----|
| 狗 MCU（底层控制） | `192.168.123.161` |
| 狗载 Jetson（一般不用 SSH） | `192.168.123.18` |
| **这台电脑（接狗口）** | `192.168.123.99`（或 `192.168.123.222`） |
| 掩码 | `255.255.255.0`（前缀 `/24`） |
| 网关 / DNS | 可空（直连狗不需要） |

可在插狗线**之前或之后**改 IP；改的是本机网口配置，不依赖狗是否已通。

Ubuntu 图形界面：设置 → 网络 → 选**接狗的那块有线** → IPv4 → **手动** → 地址 `192.168.123.99` → 掩码 `255.255.255.0` → 应用。  
不要用 DHCP，狗不给电脑分配地址。

命令行（本机推荐口 `enp2s0`；若你用的是别的口，换成真名）：

caiyuanqiangzuyijiaqin886778

```bash
ip -br link          # 看网口名；插上网线后接狗口应不再是 NO-CARRIER
sudo ip addr flush dev enp2s0
sudo ip addr add 192.168.123.99/24 dev enp2s0
sudo ip link set enp2s0 up
```

---

## 2. 确认网口名和能 ping 通

```bash
ip -br link
ip -4 -br addr
# 或
ifconfig
```

- 左边是**网口名**（本机接狗多用 `enp2s0`）。
- 不确定时：拔插接狗的网线，看哪一行 carrier / 状态变化，那个就是网口名。
- **后面 `run_real.sh` 的第二个参数必须写这个真名**，不要照抄文档里的旧写法 `eth0`。

插上狗、设好 IP 后：

```bash
ping -c 3 192.168.123.161
```

能通再继续。不通就查：是否插错口、静态 IP 是否设在接狗口上、网口是否 UP、狗是否已开机。

可选：

```bash
ping -c 3 192.168.123.18
```

这是狗载 Jetson，ping 不通也可以；底层控制走的是 `.161`。
---

## 3. 确认本机程序还在

这台机器上已有 x86 二进制，一般不用重编：

```bash
ls -l /home/dell/genesis/go2_deploy/build/go2_deploy
```

应能看到可执行文件。没有的话再编：

```bash
cd /home/dell/genesis/go2_deploy/build
cmake .. && cmake --build . -j
```

改过急停逻辑（如 `L1+B`）后需要重新编译，再上真机。

---

## 4. 第一次导入：只跑走路 `wtw`

狗放场地中央，拉好牵引绳，手柄拿在手上。

```bash
cd /home/dell/genesis/go2_deploy
bash run_real.sh wtw enp2s0
```

若接狗口不是 `enp2s0`，换成第 2 步确认的网口名。

终端应大致出现：

```text
!!! REAL ROBOT mode on interface: enp2s0
Load policy from: .../models/wtw_model.pt
Try to deactivate the service: mcf
Deactivate the service: mcf
Press START button to start!
```

卡在 `Try to deactivate the service: mcf` 一直转：网不通，或狗还没完全起来。回去 ping `.161`。

看到 `Press START button to start!` 再动手柄。

说明：真机入口会关 `mcf` 服务、用网口初始化 DDS（`ChannelFactory::Init(0, <网口>)`），与仿真 loopback 不同。

---

## 5. 手柄开机（每个动作都一样）

顺序必须是：

1. **START**（点一下，别长按）  
   终端出现 `Start!` / `Start Send Cmd!`。狗会进阻尼，**变软趴下是正常的**。
2. **L1 + R1** → Sit（趴好）
3. **L1 + R2** → Stand（等到完全站直、不晃）
4. **L1 + A** → Ctrl（切入当前这个策略）
5. 出事：
   - **L1 + Y** → 软阻尼急停（首选）
   - **L1 + B** → 僵硬锁关节（需要钉住姿态时）

L1 是左肩键，要**按住 L1 再点**另一个键。  
**不要只点 Y** 当急停（`wtw` 里单独按 Y 是调俯仰）。  
**不要只点 B** 当锁关节（`wtw` 里单独按 B 是调足隙；`nav` 里单独按 B 是开停导航）。

`wtw` 切入 Ctrl 之后：

- 左摇杆：走 / 平移（先轻轻推，别满杆）
- 右摇杆左右：转向
- 不按 L1 时 R1/R2：切步态（4 种）
- 方向键：左右调步态周期，上下调机身高度
- 不按 L1：按住 A/B 调足隙，按住 X/Y 调俯仰

走稳了再考虑别的动作。

僵硬锁（L1+B）之后若还要同一进程继续：再走 **L1+R1 Sit → L1+R2 Stand → L1+A Ctrl**。换动作建议先 L1+Y（或 L1+B）→ Ctrl+C → 再开新进程。

---

## 6. 停下来、换动作

1. **L1+Y**（或 L1+B）急停  
2. 电脑上 **Ctrl+C** 结束进程  
3. 确认狗软趴（或已锁住）、没在抽  
4. 再开下一个：

```bash
bash run_real.sh <动作名> enp2s0
```

不要开两个 `go2_deploy`。换动作必须先停旧进程。

---

## 7. 建议导入顺序（一个一个来）

先走路，再小跑，最后高动态。空翻 / 连跳要更大场地、更紧的牵引绳。

| 顺序 | 命令 | 注意 |
|------|------|------|
| 1 | `bash run_real.sh wtw enp2s0` | 第一次必做；网口名按实改 |
| 2 | `ts` 或 `simple_rl` | 只有摇杆 |
| 3 | `trot` | Ctrl 后约 0.5s 再推杆 |
| 4 | `turn` | Ctrl 后自己绕圈，推杆可改手动 |
| 5 | `walk_jump` | Ctrl 后约 0.5s；不推杆也会原地弹着走 |
| 6 | `run_250` | 站住，左摇杆**向前**才跑；优先用这条，不要先用旧的 `run` |
| 7 | `hop` | Ctrl 立刻连跳约 8s；不按 L1 点 A 再来一轮 |
| 8 | `spring_jump` | 必须站直后再 Ctrl；约 1.1s 自动跳；真机 \|τ\|≤25 |
| 9 | `handstand` | 起来后一直倒立；不按 L1 点 A 才收回 |
| 10 | `legstand` | 一直倒立，A **不能**收回，下来用 L1+Y / L1+B |
| 11 | `backflip` / `backflip_double` | 空旷 + 绳子；Ctrl 立刻翻 |
| 后 | `nav` | 真机关仿真墙；用机载雷达。关 mcf 后常无 sport 里程计，程序会用本地里程（Ctrl 朝向前 2.5m） |

**不要先导 `jump` / `jump_high`**（高动态，且 `jump` 与 `jump_high` 同源风险类似）。各动作按键细节见 [`commandline`](commandline) 真机段。

可用入口（与 `run_real.sh` 一致）：  
`wtw` `ts` `simple_rl` `nav` `handstand` `legstand` `turn` `backflip` `backflip_double` `trot` `walk_jump` `spring_jump` `run` `run_250` `jump` `hop` `jump_high` `agent`。

`agent`（自然语言 / 语音）：必须先把网和 `wtw` 开机跑通。然后：

```bash
cd /home/dell/genesis/go2_deploy_准备安装眼睛
bash run_real.sh agent enp2s0
# 另一个终端，狗麦（禁止 --source pc）：
bash scripts/listen_voice_real.sh enp2s0
```

手柄：START → L1+R1 → L1+R2 → L1+A。急停 **L1+Y**。FunASR / Cursor 发令与仿真相同，见 [`使用说明.md`](使用说明.md) 第 3 节。

---

## 8. 倒立 / 跳 / 跑（到那一步再看）

- **handstand**：Ctrl 后约 1.5s 热身再倒立，会一直维持。收回：不按 L1 点 A。急停：L1+Y / L1+B。
- **legstand**：同样一直维持，没有脚本收回。下来只能急停或停进程。
- **hop**：Ctrl 立刻跳，约 8s；A（不按 L1）再来一轮。摇杆无效。
- **spring_jump**：L1+R2 完全站直 → 再 L1+A。Ctrl 后腿会略软（切到训练 PD）。不要刚 Ctrl 完就点 A。
- **run_250**：Ctrl 后站住，左摇杆向前才跑；松开后策略减速再站。不要「一松杆就立刻 L1+Y」，除非真要急停。

仿真侧这些动作**没有**额外拖拽外力帮扶；起来/维持靠电机 PD + 策略。真机摩擦与力矩余量更差，更危险。

---

## 9. 常见问题

| 现象 | 处理 |
|------|------|
| `ping 192.168.123.161` 不通 | 网线、静态 IP 是否设在**接狗口**、网口名、是否 UP |
| 电脑没外网 | 一条线接狗时正常；测完把公司网线插回 `enp0s31f6` |
| 卡在 deactivate `mcf` | 狗没完全开机，或网口名填错 |
| 按 START 没反应 | 手柄没配对到狗；或网断了读不到 `wireless_remote` |
| START 后狗软了 | 正常，接着 Sit → Stand |
| 两个程序抢狗 | 只留一个 `go2_deploy`，关掉 App 遥控 |
| 不知道网口名 | 拔插网线看 `ifconfig` 哪一块出现/消失 |
| 想确认底层在说话 | 终端应周期性打 `Performance: mean: ... ms` 和 `Current State:` |
| L1+B 后想再走 | `L1+R1` Sit 起重新开机流程；或 Ctrl+C 后重开进程 |
| 只按 Y / 只按 B 没急停 | 必须按住 **L1** |
| `nav` 按 B 没反应 | **点按** B（不要按住、不要带 L1）；须已 L1+A 进 Ctrl；终端应有 `[nav] goal[...]` 再按 B 看 `[nav] START` |
| `nav` 不绕箱子 | 终端 `hits=` 应 >0（雷达在转）；箱子放路径中间勿压住终点；高度约 0.1–0.5m 易被占用切片看见 |

---

## 10. 和仿真的对应关系

| 仿真 | 真机 |
|------|------|
| Enter | START |
| 按住 Q 再点 Z / X / C / V | L1+R1 / L1+R2 / L1+A / L1+Y（软阻尼） |
| 按住 Q 再点 B | L1+B（僵硬锁） |
| WASD / J L | 左摇杆 / 右摇杆左右 |
| `bash run_sim.sh wtw` | `bash run_real.sh wtw enp2s0`（网口名按实改） |
| DDS：`lo`，domain 相关走仿真配置 | DDS：真实网口名 |

同一套 `build/go2_deploy`、同一套 yaml 和 `.pt`。真机只是多传了网口名。

---

## 核对清单（上真机前 30 秒）

- [ ] 牵引绳 + 空旷场地 + 急停口令（L1+Y / L1+B）已说清  
- [ ] 一条线接狗；接狗口（多为 `enp2s0`）已是 `192.168.123.99/24`；`ping 192.168.123.161` 通  
- [ ] `ls build/go2_deploy` 存在；未开 `run_sim.sh`；App 不发运动指令  
- [ ] 第一次命令是 `bash run_real.sh wtw <接狗网口名>`  
- [ ] 手柄顺序：START → L1+R1 → L1+R2 → L1+A；出事 L1+Y  

先把网线、静态 IP、`ping 192.168.123.161` 做通，再用 `wtw` 走完 START → Sit → Stand → Ctrl。这一步稳了，再按第 7 节往下加动作。
