# go2-rsvis

宇树 Go2 的技能可视化、导航遥控与语音仿真参考实现。浏览器门户的软件名是 **R.S.V.I.S.**（机器人技能可视化演示交互系统）。

克隆本仓库后，按下面的环境、链接和编译步骤，可以复现同一套演示：门户里启动技能、导航、运动遥控和动作对照；语音页用麦克风下口令，MuJoCo 里的 Go2 执行对应动作，三维画面和中文播报回到浏览器。

仓库含动作对照视频、策略权重和预编译依赖，总体约 **2.2 GB**。

<p>
  <img alt="Ubuntu 22.04" src="https://img.shields.io/badge/Ubuntu-22.04-E95420?style=flat-square&logo=ubuntu&logoColor=white">
  <img alt="x86_64" src="https://img.shields.io/badge/platform-x86__64-555555?style=flat-square">
  <img alt="Python 3.10" src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="MuJoCo 3.2.7" src="https://img.shields.io/badge/MuJoCo-3.2.7-1f6feb?style=flat-square">
</p>

## 目录

- [功能](#功能)
- [系统结构](#系统结构)
- [仓库结构](#仓库结构)
- [环境要求](#环境要求)
- [复现](#复现)
  - [1. 检出并核对](#1-检出并核对)
  - [2. 固定依赖路径](#2-固定依赖路径)
  - [3. 门户的 Python 环境](#3-门户的-python-环境)
  - [4. 启动门户](#4-启动门户)
  - [5. 编译仿真器与控制器](#5-编译仿真器与控制器)
  - [6. 语音听写与播报](#6-语音听写与播报)
  - [7. 启动语音仿真](#7-启动语音仿真)
  - [8. 命令行验收](#8-命令行验收)
- [模块说明](#模块说明)
- [故障排查](#故障排查)
- [上游项目](#上游项目)

---

## 功能

| 模块 | 入口 | 做什么 |
| --- | --- | --- |
| 门户 | <http://localhost:8090> | 查看各演示状态，一键启动 |
| 技能演示 | 8081 | 底栏五个技能，Genesis 三维窗口 |
| 导航演示 | 8082 | 点地设终点 |
| 运动遥控 | 8083 | 按住 <kbd>WASD</kbd> 遥控 |
| 动作对照 | <http://localhost:8090/showcase/> | 仿真与真机视频对照 |
| 语音仿真 | 8084，三维 8184 | 麦克风口令驱动 MuJoCo 中的 Go2，并回传中文播报 |

技能页：<kbd>1</kbd>–<kbd>5</kbd> 选技能，<kbd>R</kbd> 重来，<kbd>Esc</kbd> 停止，<kbd>F</kbd> 相机。导航：<kbd>空格</kbd> 开停，<kbd>T</kbd> / <kbd>Y</kbd> 调速。遥控：按住 <kbd>WASD</kbd> / <kbd>QE</kbd>，松开停止，<kbd>B</kbd> 急停。语音仿真急停是 MuJoCo 窗口 focused 时按 <kbd>Q</kbd>+<kbd>V</kbd>。

## 系统结构

```mermaid
flowchart LR
  browser["浏览器"] --> hub["newtest 门户"]
  hub --> genesis["Genesis 技能 / 导航 / 遥控"]
  hub --> voice["语音页"]
  voice --> asr["SenseVoice 听写"]
  voice --> brain["指令解析"]
  brain --> deploy["go2_deploy"]
  deploy --> sim["unitree_mujoco"]
  sim --> pose["go2_pose_dump"]
  pose --> view["浏览器三维视图"]
  deploy --> tts["Piper 中文播报"]
```

门户、技能、导航、遥控走 conda 环境 `lr_gen`。听写和播报各自使用 `go2_deploy` 下的虚拟环境，不装进 `lr_gen`。

仿真器和控制器在源码里写死了四个依赖位置。仓库已经带上对应文件，复现时用软链接或安装指回去，不必再下载：

| 程序查找的路径 | 仓库中的位置 |
| --- | --- |
| `$HOME/unitree_mujoco` | `unitree_mujoco/` |
| `$HOME/local/mujoco-3.2.7` | `third_party/mujoco-3.2.7/` |
| `$HOME/libtorch` | `third_party/libtorch/` |
| `/opt/unitree_robotics` | `third_party/unitree_robotics/`（安装到 `/opt`） |

## 仓库结构

> [!IMPORTANT]
> 运行时代码按相对路径查找 `newtest/`、`go2_deploy/`、`unitree_mujoco/`、`third_party/`、`动作整合包/`。请保持这些目录的名字和相对位置不变。

```text
go2-rsvis/
  README.md
  newtest/                                             # 门户与 Genesis 演示（约 1.1 GB，含动作对照视频）
  go2_deploy/                                          # 语音仿真调用的部署目录（约 143 MB）
  动作整合包/                                          # 改过的训练 / 评估源码（约 79 MB）
    INDEX.md                                           # 技能名 ↔ 源码、上游仓库、部署入口
    turn/                                              # 绕圈走
    handstand_timed_v4/                                # 定时后脚倒立
    legstand_timed_v2/                                 # 定时前脚倒立
    run_250/                                           # 奔跑
    hop/                                               # 连续小跳
  unitree_mujoco/                                      # 带自动启动补丁的 MuJoCo 仿真器（约 29 MB）
  third_party/
    mujoco-3.2.7/                                      # MuJoCo 3.2.7 预编译库（19 MB）
    libtorch/                                          # LibTorch 2.8.0 CPU（777 MB）
    unitree_robotics/                                  # unitree_sdk2 安装树（44 MB）
```

技能名和训练入口的对照见 [`动作整合包/INDEX.md`](动作整合包/INDEX.md)。

---

## 环境要求

| 项目 | 要求 |
| --- | --- |
| 系统 | Ubuntu 22.04 x86_64。脚本按 bash、apt、conda 编写 |
| 显卡 | NVIDIA 显卡和驱动。参考机为 RTX 3090，驱动 580，CUDA 12.6。复现机上 `nvidia-smi` 能看到卡即可 |
| 图形桌面 | 已登录的图形会话。仿真窗口画在 `DISPLAY=:0`。只有 SSH、没有 X11 时，窗口起不来，狗也不会动 |
| 内存 | 建议 16 GB 以上。技能和导航会加载 Genesis |
| 浏览器 | Chrome、Edge 或 Firefox。麦克风页面要在**运行仿真的这台机器上**打开 <http://localhost:8084>。从别的电脑用 IP 访问时，浏览器会拒绝麦克风 |

确认图形和显卡：

```bash
ls /tmp/.X11-unix
echo "DISPLAY=${DISPLAY:-未设置}"
nvidia-smi
```

应能看到 `X0` 之类的套接字，并且 `nvidia-smi` 打印出显卡。然后安装编译依赖：

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential cmake git wget unzip curl \
  gcc-11 g++-11 \
  libyaml-cpp-dev libeigen3-dev libboost-all-dev \
  libspdlog-dev libfmt-dev \
  libglfw3-dev libxinerama-dev libxcursor-dev libxi-dev \
  libgl1-mesa-dev libglu1-mesa-dev \
  libopencv-dev libboost-program-options-dev \
  python3-venv python3-dev ffmpeg \
  pkg-config
```

> [!NOTE]
> 系统自带的 gcc 9 编不过这套仿真，后面的编译命令指定 gcc-11。

如果还没有 conda：

```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
# 按提示安装到家目录，然后重新打开终端
```

---

## 复现

下文用 `$REPO` 表示仓库根目录。克隆到其他位置时，把 `$HOME/go2-rsvis` 换成实际路径。

### 1. 检出并核对

```bash
export REPO="${REPO:-$HOME/go2-rsvis}"
cd "$REPO"
```

下面的检查都应通过：

```bash
test -x "$REPO/newtest/run.sh"
test -f "$REPO/go2_deploy/run_sim.sh"
test -f "$REPO/go2_deploy/models/trot.pt"
test -f "$REPO/go2_deploy/voices/zh_CN-huayan-medium.onnx"
test -f "$REPO/go2_deploy/src/go2_pose_dump.cpp"
test -f "$REPO/third_party/mujoco-3.2.7/lib/libmujoco.so.3.2.7"
test -f "$REPO/third_party/libtorch/lib/libtorch.so"
test -f "$REPO/动作整合包/INDEX.md"
test -f "$REPO/动作整合包/legstand_timed_v2/weights/model_8000.pt"
grep -n "auto START" "$REPO/unitree_mujoco/simulate/src/unitree_sdk2_bridge.h"
```

最后一条要能搜到 `auto START`。这是相对上游仿真器的补丁：控制器加载完成之前会反复按启动键，直到真正收到电机指令，再自动坐下、站立、进入控制。没有这段的官方仿真器里，语音能识别，狗不会走。

### 2. 固定依赖路径

执行一次。

> [!IMPORTANT]
> 目标位置已有同名目录、且不是符号链接时，不要直接覆盖，先改名备份。

```bash
export REPO="${REPO:-$HOME/go2-rsvis}"

# 仿真器源码
if [[ -e "$HOME/unitree_mujoco" && ! -L "$HOME/unitree_mujoco" ]]; then
  echo "已存在 $HOME/unitree_mujoco，请先改名备份后再执行后面的 ln"
else
  ln -sfn "$REPO/unitree_mujoco" "$HOME/unitree_mujoco"
fi

# MuJoCo 3.2.7。不能用系统里的 3.1x / 3.12
mkdir -p "$HOME/local"
if [[ -e "$HOME/local/mujoco-3.2.7" && ! -L "$HOME/local/mujoco-3.2.7" ]]; then
  echo "已存在 $HOME/local/mujoco-3.2.7，请先改名备份"
else
  ln -sfn "$REPO/third_party/mujoco-3.2.7" "$HOME/local/mujoco-3.2.7"
fi

# LibTorch 2.8.0 CPU
if [[ -e "$HOME/libtorch" && ! -L "$HOME/libtorch" ]]; then
  echo "已存在 $HOME/libtorch，请先改名备份"
else
  ln -sfn "$REPO/third_party/libtorch" "$HOME/libtorch"
fi

# unitree_sdk2。仿真器的 CMake 只搜索 /opt/unitree_robotics
sudo mkdir -p /opt
sudo cp -a "$REPO/third_party/unitree_robotics" /opt/unitree_robotics
echo "/opt/unitree_robotics/lib" | sudo tee /etc/ld.so.conf.d/unitree_robotics.conf
sudo ldconfig
```

确认：

```bash
readlink -f "$HOME/unitree_mujoco"
readlink -f "$HOME/local/mujoco-3.2.7"
readlink -f "$HOME/libtorch"
ls /opt/unitree_robotics/lib/libunitree_sdk2.a
ldconfig -p | grep libddsc.so
```

`libddsc.so` 应指向 `/opt/unitree_robotics/lib/libddsc.so`。

### 3. 门户的 Python 环境

门户、技能、导航、遥控使用这个 conda 环境。语音听写和播报用[第 6 节](#6-语音听写与播报)的另两个虚拟环境。

参考开发环境是 conda `genesisEx`（Python 3.11、torch 2.12+cu126、genesis 1.0.0、viser 1.0.30）。复现时不必逐字对齐这些版本，按下面安装即可。

```bash
export REPO="${REPO:-$HOME/go2-rsvis}"
conda create -n lr_gen python=3.10 -y
conda activate lr_gen
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
cd "$REPO/newtest"
pip install -e ".[genesis]"
```

检查：

```bash
python - <<'PY'
import torch, genesis, viser
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("genesis", getattr(genesis, "__version__", "ok"), "has init", hasattr(genesis, "init"))
print("viser", viser.__version__)
PY
```

> [!WARNING]
> `torch.cuda.is_available()` 应为 `True`。如果是 `False`，技能和导航会失败或极慢；可以临时加 `--cpu`，帧率不足以用于正式演示。

没有 GPU 时的启动方式见[第 7 节](#7-启动语音仿真)。

### 4. 启动门户

这一步还不需要编译 C++。

> [!IMPORTANT]
> 必须在刚装好的 conda 环境里启动。用系统自带的 `python3` 会缺 Genesis。

```bash
export REPO="${REPO:-$HOME/go2-rsvis}"
conda activate lr_gen
cd "$REPO"
export DISPLAY="${DISPLAY:-:0}"
./newtest/run.sh hub --port 8090
```

浏览器打开 <http://localhost:8090>。

| 模块 | 地址 | 作用 |
| --- | --- | --- |
| 门户 | <http://localhost:8090> | 首页，一键启动各演示 |
| 技能演示 | 8081 | 底栏五个技能 |
| 导航演示 | 8082 | 点地设终点 |
| 运动遥控 | 8083 | <kbd>WASD</kbd> 遥控 |
| 动作对照 | <http://localhost:8090/showcase/> | 仿真/真机视频对照，视频在 `newtest/展示/` |
| 语音仿真 | 8084，三维 8184 | 第 5、6 节完成之前不要点 |

> [!IMPORTANT]
> 门户上的「启动并打开」会用**启动门户的那个 Python** 拉起子进程。hub 必须由 `lr_gen` 启动。

验收：首页能开；进入技能演示能看到 Go2 并播放一个技能；动作对照页面能播放视频。

通过后可以按 <kbd>Ctrl</kbd>+<kbd>C</kbd> 停掉门户，再编译语音仿真。也可以先不停，编译不冲突。

### 5. 编译仿真器与控制器

需要编出三个程序：

| 程序 | 作用 |
| --- | --- |
| `$HOME/unitree_mujoco/simulate/build/unitree_mujoco` | 物理仿真 |
| `go2_deploy/build/go2_deploy` | 策略与语音指令调度 |
| `go2_deploy/build/go2_pose_dump` | 把仿真姿态发给浏览器三维视图 |

```bash
export CC=/usr/bin/gcc-11
export CXX=/usr/bin/g++-11
export REPO="${REPO:-$HOME/go2-rsvis}"
DEPLOY="$REPO/go2_deploy"

cmake -S "$HOME/unitree_mujoco/simulate" -B "$HOME/unitree_mujoco/simulate/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$HOME/local/mujoco-3.2.7;/opt/unitree_robotics" \
  -Dmujoco_DIR="$HOME/local/mujoco-3.2.7/lib/cmake/mujoco"
cmake --build "$HOME/unitree_mujoco/simulate/build" -j --target unitree_mujoco

cmake -S "$DEPLOY" -B "$DEPLOY/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$HOME/libtorch;/opt/unitree_robotics"
cmake --build "$DEPLOY/build" -j --target go2_deploy go2_pose_dump
```

`mujoco_DIR` 必须指向 3.2.7。机器上如果还装过别的 MuJoCo，以这条为准。编译结束后检查：

```bash
test -x "$HOME/unitree_mujoco/simulate/build/unitree_mujoco" && echo sim_ok
test -x "$DEPLOY/build/go2_deploy" && echo ctrl_ok
test -x "$DEPLOY/build/go2_pose_dump" && echo pose_ok
grep -n "mujoco_DIR" "$HOME/unitree_mujoco/simulate/build/CMakeCache.txt" | head -3
```

`mujoco_DIR` 那一行应包含 `mujoco-3.2.7`。

运行时还要能找到 MuJoCo 动态库。`run_sim.sh` 和语音页会自己加上 `$HOME/local/mujoco-3.2.7/lib`。手动试跑时：

```bash
export LD_LIBRARY_PATH="$HOME/local/mujoco-3.2.7/lib:${LD_LIBRARY_PATH:-}"
ldd "$HOME/unitree_mujoco/simulate/build/unitree_mujoco" | grep -E "not found|mujoco|ddsc" || true
ldd "$DEPLOY/build/go2_deploy" | grep "not found" || echo "go2_deploy libs ok"
ldd "$DEPLOY/build/go2_pose_dump" | grep "not found" || echo "pose libs ok"
```

> [!CAUTION]
> 出现 `not found` 就不要继续。常见原因是第 2 节的 `ldconfig` 没做，或 `LD_LIBRARY_PATH` 里没有 MuJoCo 3.2.7。

### 6. 语音听写与播报

> [!IMPORTANT]
> 以下都在 `go2_deploy/` 里做。用系统或 conda **base** 的 `python3` 创建虚拟环境即可，不要把这些包装进 `lr_gen`。

```bash
export REPO="${REPO:-$HOME/go2-rsvis}"
DEPLOY="$REPO/go2_deploy"
cd "$DEPLOY"
```

#### 6.1 听写 `.venv-voice`

参考机是 Python 3.12 + PyTorch CUDA。复现机用带 CUDA 的 PyTorch 即可，版本不必相同。

```bash
python3 -m venv .venv-voice
source .venv-voice/bin/activate
python -m pip install -U pip wheel
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install funasr sounddevice soundfile numpy kaldi-native-fbank
python -c "import torch,funasr; print(torch.__version__, torch.cuda.is_available())"
deactivate
```

`torch.cuda.is_available()` 最好是 `True`。没有显卡时听写仍可能用 CPU 跑，但第一句会很慢。

第一次识别会从 ModelScope 下载 `iic/SenseVoiceSmall` 到 `~/.cache/modelscope`。机器需要能访问 <https://www.modelscope.cn>。

> [!WARNING]
> `scripts/setup_voice.sh` 会查找开发机路径 `/home/dell/genesis/FunASR`。该目录不在本仓库中，不要运行那个脚本，按上面的命令从 PyPI 安装。

#### 6.2 播报 `.venv-piper`

浏览器里的播报只合成 wav，不走 USB 耳机。但 `run_sim.sh agent` 仍会启动 Piper HTTP（`127.0.0.1:59127`）。这个环境缺失时，仿真脚本会在中途退出。

音色已经在 `voices/zh_CN-huayan-medium.onnx`，不用再下载。

```bash
cd "$DEPLOY"
python3 -m venv .venv-piper
source .venv-piper/bin/activate
python -m pip install -U pip
python -m pip install "piper-tts[zh,http]"
deactivate

bash scripts/piper_server.sh start
bash scripts/say.sh --no-play "你好，语音播报已安装。"
```

第二条应生成 wav，不要求机器上有 USB 声卡。

#### 6.3 确认语音页使用的 Python

语音页固定使用：

```text
go2_deploy/.venv-voice/bin/python
```

```bash
test -x "$DEPLOY/.venv-voice/bin/python" && echo voice_py_ok
test -x "$DEPLOY/.venv-piper/bin/python" && echo piper_py_ok
```

#### 6.4 DeepSeek 密钥

```bash
cd "$DEPLOY"
cp .env.example .env
```

用编辑器打开 `.env`，填入自己的密钥：

```text
DEEPSEEK_API_KEY=sk-你的密钥
DEEPSEEK_MODEL=deepseek-flash
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_TIMEOUT_S=6
```

> [!TIP]
> 「直行一米」「向左转」这类短指令走本地快路径，**没有密钥也能发令**。多步或含糊的句子需要密钥，否则日志里出现 `BRAIN_NEED_KEY`。

> [!CAUTION]
> 不要把填好的 `.env` 提交进仓库，也不要随仓库发给别人。

### 7. 启动语音仿真

图形桌面已登录，并且第 3 节的环境已激活：

```bash
export REPO="${REPO:-$HOME/go2-rsvis}"
conda activate lr_gen
cd "$REPO"
export DISPLAY="${DISPLAY:-:0}"
./newtest/run.sh hub --port 8090
```

浏览器打开 <http://localhost:8090>，在首页启动「语音仿真」。也可以单独起语音页：

```bash
export REPO="${REPO:-$HOME/go2-rsvis}"
conda activate lr_gen
cd "$REPO"
export DISPLAY="${DISPLAY:-:0}"
./newtest/run.sh voice --port 8084
```

| 页面 | 地址 |
| --- | --- |
| 语音页 | <http://localhost:8084/> |
| 三维 | <http://localhost:8184/> （一般不用单独开，语音页里已经嵌好） |

没有 NVIDIA GPU 时，技能 / 导航 / 遥控可以：

```bash
./newtest/run.sh skills --port 8081 --cpu
./newtest/run.sh nav --port 8082 --cpu
./newtest/run.sh play --port 8083 --cpu
```

语音仿真的物理引擎不使用这个 `--cpu` 开关。它依赖[第 5 节](#5-编译仿真器与控制器)编出的程序和[第 2 节](#2-固定依赖路径)的 MuJoCo。

启动语音仿真后，桌面上应出现 MuJoCo 窗口。等十几秒到一分钟（要加载多份策略）。看日志：

```bash
tail -f "$REPO/newtest/logs/voice-sim.log"
```

应按这个顺序出现：

```text
[sim] auto START
Press START button to start!
Start!
Start Send Cmd!
[sim] auto Sit (L1+R1)
[sim] auto Stand (L1+R2)
[sim] auto Ctrl (L1+A)
[agent] CTRL reset → official IdleStand
```

看到 `CTRL reset` 之后，再在网页上按住「按住说话」。说「直行一米」。日志里应继续出现：

```text
[agent] queued skill=trot
[agent] IdleStand → ArmSkill skill=trot
```

浏览器能听到中文，三维里的狗离开原地。

> [!WARNING]
> 同一台机器不要同时开第二个 `unitree_mujoco`。

| 端口 | 用途 |
| --- | --- |
| 8090 | 门户 |
| 8081 / 8082 / 8083 | 技能 / 导航 / 遥控 |
| 8084 | 语音页和麦克风 WebSocket |
| 8184 | 语音三维 |
| 59127 | Piper 播报 |
| DDS domain 1，网卡 `lo` | 仿真和姿态转发 |

### 8. 命令行验收

不使用麦克风时，确认已经看到 `CTRL reset`，然后：

```bash
export REPO="${REPO:-$HOME/go2-rsvis}"
DEPLOY="$REPO/go2_deploy"
bash "$DEPLOY/scripts/send_agent_cmd.sh" \
  '{"action":"skill","skill":"trot","vx":0.4,"dx":1.0,"id":"verify_trot"}'
```

`/tmp/go2_agent_result.jsonl` 最后应有 `verify_trot` 的 `succeeded`。仿真里的狗大约向前走 1 米。

其它技能名与 `models/`、`params/` 对应，例如 `handstand`、`backflip`、`hop`、`run_250`。语音页正常使用时不需要手写这些 JSON。

---

## 模块说明

### `newtest/`

门户和 Genesis 演示，不依赖外部 LeggedGym 仓库。

| 路径 | 作用 |
| --- | --- |
| [`run.sh`](newtest/run.sh) | 入口。`hub`、`skills`、`nav`、`play`、`voice` |
| [`hub.py`](newtest/hub.py) | 门户，以及「启动并打开」 |
| [`frontend/`](newtest/frontend/) | 门户页面 |
| [`展示/`](newtest/展示/) | 动作对照视频 |
| `skills/`、`nav/`、`play/` | 三个 Genesis 演示 |
| [`voice/`](newtest/voice/) | 浏览器麦克风、Viser 三维、拉起仿真和听写进程 |
| `weights/`、`assets/`、`vendor/` | 技能和导航的权重与模型 |
| [`pyproject.toml`](newtest/pyproject.toml) | `pip install -e ".[genesis]"` |

### `go2_deploy/`

| 路径 | 作用 |
| --- | --- |
| [`run_sim.sh`](go2_deploy/run_sim.sh) | 启动 MuJoCo 和 `go2_deploy agent`。语音页调用的是 `bash run_sim.sh agent` |
| [`include/agent_orchestrator.hpp`](go2_deploy/include/agent_orchestrator.hpp) | 读 `/tmp/go2_agent_cmd.jsonl` 并调度技能。进入 Ctrl 时**保留**已经排队的语音指令 |
| [`src/go2_pose_dump.cpp`](go2_deploy/src/go2_pose_dump.cpp) | 订阅仿真 DDS，把各连杆位姿打成 JSON，供浏览器显示 |
| `models/*.pt` | 各技能权重，约 25 MB |
| [`params/`](go2_deploy/params/) | 技能配置 |
| [`scenes/scene_nav.xml`](go2_deploy/scenes/scene_nav.xml) | 语音仿真使用的场景 |
| `voices/zh_CN-huayan-medium.onnx` | 中文音色 |
| [`scripts/say.sh`](go2_deploy/scripts/say.sh) | 合成语音。网页路径使用 `--no-play` |
| [`scripts/deepseek_brain.py`](go2_deploy/scripts/deepseek_brain.py) | 听写文本变成技能 JSON |
| [`.env.example`](go2_deploy/.env.example) | 密钥模板 |

### `unitree_mujoco/`

宇树 MuJoCo 仿真。[`simulate/src/unitree_sdk2_bridge.h`](unitree_mujoco/simulate/src/unitree_sdk2_bridge.h) 里的自动启动是本仓库相对官方仓库的必要修改。官方逻辑只按一次 START，常常按在控制器就绪之前。

自动顺序：反复 START，直到仿真收到 lowcmd → Sit（<kbd>Q</kbd>+<kbd>Z</kbd>）→ Stand（<kbd>Q</kbd>+<kbd>X</kbd>）→ Ctrl（<kbd>Q</kbd>+<kbd>C</kbd>）。

### `third_party/`

| 目录 | 说明 |
| --- | --- |
| `mujoco-3.2.7` | 与这份 `unitree_mujoco` 匹配的版本 |
| `libtorch` | `2.8.0+cpu`，只给 `go2_deploy` 编译和加载 `.pt`。门户 conda 里的 CUDA 版 PyTorch 是另一份，不要互相覆盖 |
| `unitree_robotics` | DDS 和 `unitree_sdk2`，安装到 `/opt/unitree_robotics` |

### `动作整合包/`

> [!NOTE]
> 把演示跑通**不依赖**这个目录。这里放的是本仓库改过的动作训练与评估代码，方便对照和继续训练。未改动的动作（如 `wtw`、`trot`、`backflip` 等）不附源码，只在对照表里给上游仓库链接。

- **[`INDEX.md`](动作整合包/INDEX.md)**：每个部署技能名 ↔ 本仓库源码路径或外部仓库、训练/评估命令、`run_sim.sh` 入口
- 本仓库中改过的五项源码：

| 目录 | 说明 |
| --- | --- |
| [`turn/`](动作整合包/turn/) | 绕圈走 |
| [`handstand_timed_v4/`](动作整合包/handstand_timed_v4/) | 定时后脚倒立 → 部署 `handstand_timed` |
| [`legstand_timed_v2/`](动作整合包/legstand_timed_v2/) | 定时前脚倒立 → 部署 `legstand_timed` |
| [`run_250/`](动作整合包/run_250/) | 奔跑 |
| [`hop/`](动作整合包/hop/) | 连续小跳 |

部署权重仍在 `go2_deploy/models/`（例如 `legstand_timed.pt`、`run_250.pt`）。本目录里带的是对应推荐训练 checkpoint，供评估或继续训练。

Isaac Gym 类任务（`handstand_timed` / `legstand_timed`）需自行克隆 [My_unitree_go2_gym](https://github.com/yusongmin1/My_unitree_go2_gym)，再按各子目录 `notes/APPLY.md` 覆盖代码。细节以 [`动作整合包/INDEX.md`](动作整合包/INDEX.md) 为准。

---

## 故障排查

| 现象 | 处理 |
| --- | --- |
| 门户能开，技能页报没有 genesis | hub 不是在 `lr_gen` 里启动的。停掉后 `conda activate lr_gen` 再运行 `run.sh` |
| 语音页日志说缺少 `run_sim.sh` | `newtest` 和 `go2_deploy` 不在同一层，或目录被改名 |
| `Missing sim binary` | 第 5 节没编出 `$HOME/unitree_mujoco/simulate/build/unitree_mujoco`，或第 2 节的软链接没做成 |
| 仿真窗口不出现 | `DISPLAY` 为空，或当前用户看不到 `/tmp/.X11-unix/X0`。在图形桌面的终端里启动 |
| 听得到「直行一米」，狗不动。日志只有 `Press START` 和 `queued`，没有 `Start!` | 仿真器不是本仓库这份，或补丁被官方源码覆盖。检查 `unitree_sdk2_bridge.h` 里是否还有 `auto START`，然后重新编译 `unitree_mujoco` |
| 有 `Start!` 和 `CTRL reset`，但开口令之前下的指令没执行 | `agent_orchestrator.hpp` 的 `reset()` 里如果出现 `queue_.clear()`，进入 Ctrl 会丢掉队列。本仓库这份没有这行，不要换成旧文件 |
| 仿真窗口里的狗在动，浏览器里的网格不动 | `go2_pose_dump` 没编出来，或找不到 `libmujoco.so.3.2.7` |
| 浏览器没有播报 | `.venv-piper` 或 `voices/zh_CN-huayan-medium.onnx` 缺失，或 59127 没起来。看 `voices/piper_http.log` |
| 只有短口令有效 | `.env` 没有 `DEEPSEEK_API_KEY`，或访问不了 [`api.deepseek.com`](https://api.deepseek.com) |
| 第一次说话很久没有文字 | 正在下载 SenseVoiceSmall。确认能打开 [modelscope.cn](https://www.modelscope.cn) |
| 编译报找不到 mujoco，或链到了 3.12 | 补上 `-Dmujoco_DIR=$HOME/local/mujoco-3.2.7/lib/cmake/mujoco` 后删掉 `simulate/build` 再配一次 |
| 编译报找不到 unitree_sdk2 | `/opt/unitree_robotics` 没装好，或没执行 `ldconfig` |
| `libddsc.so` not found | 第 2 节的 `/etc/ld.so.conf.d/unitree_robotics.conf` 和 `sudo ldconfig` |

停掉门户：在运行 `run.sh hub` 的终端按 <kbd>Ctrl</kbd>+<kbd>C</kbd>。语音仿真若是从门户拉起的，在首页点停止；若仍有残留：

```bash
pkill -f "newtest.voice.app" || true
pkill -x unitree_mujoco || true
pkill -x go2_deploy || true
pkill -x go2_pose_dump || true
```

---

## 上游项目

本仓库在这些项目上做了集成和少量修改。未改动的技能只在 [`动作整合包/INDEX.md`](动作整合包/INDEX.md) 中给出上游链接。

| 组件 | 来源 |
| --- | --- |
| Genesis 仿真与示例 | [genesis-world](https://github.com/Genesis-Embodied-AI/genesis-world) |
| Go2 MuJoCo 仿真 | 上游 unitree_mujoco；自动启动补丁在 `unitree_mujoco/simulate/src/unitree_sdk2_bridge.h` |
| 行走 / 地形等未改动作 | [LeggedGym-Ex](https://github.com/lupinjia/LeggedGym-Ex) |
| 倒立、小跑等 Isaac Gym 任务 | [My_unitree_go2_gym](https://github.com/yusongmin1/My_unitree_go2_gym) |
| 后空翻播放 | [genesis-world `go2_backflip.py`](https://github.com/Genesis-Embodied-AI/genesis-world/blob/main/examples/locomotion/go2_backflip.py)、[Genesis-backflip](https://github.com/ziyanx02/Genesis-backflip) |
| 听写 | [FunASR](https://github.com/modelscope/FunASR) / ModelScope `iic/SenseVoiceSmall` |
| 中文播报 | [Piper](https://github.com/OHF-Voice/piper1-gpl) |

`third_party/` 中的 MuJoCo、LibTorch、unitree_sdk2 保持上游版本，供本仓库这套源码直接链接。

[返回目录](#目录)
