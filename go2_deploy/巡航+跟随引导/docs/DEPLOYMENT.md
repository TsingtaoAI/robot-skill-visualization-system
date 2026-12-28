# 从空目录部署

> **精简交付版**　默认使用 Jetson 已有的 CUDA 11.4、TensorRT 8.5.2、cuDNN 8.6 和 TBB。跟随程序如需 11 个私有库副本，请按[安装说明](INSTALLATION.md)在首次安装前导入可选补充包。系统驱动和编译环境仍需现场提供。

本手册面向匹配原机环境的工程师。命令在对应主机的 Bash 终端执行。工作站和 Jetson 都需取得同一版本源码并进入仓库根目录。示例使用 `~/Go2-Studio`。工作站目录请使用英文路径，避免空格和特殊字符。

## 1. 交接前检查

1. 核对 [依赖和硬件基线](DEPENDENCIES.md)。在两台主机上将主包解压到用户主目录，保留 `~/Go2-Studio/external/` 的原始结构。配置前在 `~/Go2-Studio` 内执行 `python3 -B ops/verify_delivery.py`。
2. 记录 Jetson 的局域网 IPv4、D435i 机身序列号、真实设备的 SSH 主机指纹和声卡。以下 `GO2_IP` 和 `GO2_SERIAL` 需使用部署现场的值。机载目录和机身网卡按 `unitree` 用户与 `eth0` 布置。
3. 已有部署时，先停止任务并在现场确认机身静止。备份工作站配置及数据目录、机载的程序、用户服务、地图和运行记录。新旧配置、模型和任务会话分开保管。以下是**全新安装**流程，别在运行目录里合并文件。
4. 模型与来宾影像使用需由项目方确认授权范围。如尚未获准向云端发送图片，保持云端视觉服务关闭。

## 2. Jetson 机载端

先检查底层环境。在机载普通用户终端输入真实的 D435i 序列号。

```bash
cd ~/Go2-Studio
read -rp 'D435i serial > ' GO2_SERIAL
ARCHIVE="$HOME/Go2-Studio/external/Go2-Follow-Jetson-ARM64-compact.zip"
uname -m
/usr/bin/python3 -V
source /opt/ros/foxy/setup.bash
source /home/unitree/cyclonedds_ws/install/local_setup.bash
/usr/bin/python3 -c 'import rclpy, numpy, scipy, yaml, cv2, unitree_sdk2py'
pkg-config --modversion opencv4 realsense2
aplay -l
/usr/bin/python3 ops/assets.py check "$ARCHIVE"
```

### 生成待部署目录

```bash
/usr/bin/python3 ops/assets.py jetson "$ARCHIVE"
/usr/bin/python3 ops/stage_robot.py --serial "$GO2_SERIAL" --target "$HOME/go2-staging" --follow "$HOME/Go2-Follow"
read -rp 'Unitree SDK2 root > ' SDK_ROOT
bash ops/build_native.sh "$HOME/go2-staging" "$SDK_ROOT"
```

`ops/assets.py` 先核对压缩包整体摘要，再逐文件校验解出的资源。`ops/stage_robot.py` 生成 `slam2d_ws` 和 `person_runtime`，包含机载 Python 模块、相机采集端、语音接收端、两份 TensorRT 引擎及本机相机配置。`ops/build_native.sh` 用机载 SDK2、OpenCV、RealSense 和 CUDA 开发文件编译前相机采集器、后视推理和前视推理程序，并检查动态库是否缺失。传入的 SDK2 目录需含 `include/unitree/robot/go2/video/video_client.hpp` 及对应 ARM64 库。

如果已有 `~/nav_thesis_sec`，先按现场迁移方案处理，勿覆盖已有地图及在运行的任务。新安装必须先将暂存目录就位，再运行跟随包安装脚本，后者会创建共用的运行目录。

```bash
test ! -e "$HOME/nav_thesis_sec" && mv -T -n "$HOME/go2-staging" "$HOME/nav_thesis_sec"
test -x "$HOME/nav_thesis_sec/person_runtime/worker"
test -x "$HOME/nav_thesis_sec/slam2d_ws/sec_camera/camera_sample"
(cd "$HOME/Go2-Follow" && bash install.sh)
```

每一步成功后再继续。若只部署接待和导航，仍需两份模型，跟随的私有运行环境安装可以晚些执行。不要在仓库的 `follower/` 子目录直接执行 `install.sh`，该子目录只有源码和清单。

### 机载接待观察服务

确认不存在同名旧服务。使用普通用户的 systemd，不需要用 root 执行应用。

```bash
mkdir -p ~/.config/systemd/user
cp -n ops/go2-observer.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user start go2-observer.service
systemctl --user status go2-observer.service --no-pager
test -S "$HOME/nav_thesis_sec/person_runtime/observer.sock"
```

服务接收机载观测请求，按需打开后视相机。此流程未配置无人值守自启。机载重启后请核对用户会话和服务状态。若实际系统已有守护进程使用相同套接字或相机，先识别原服务并在维护时段完成切换。

## 3. Ubuntu 工作站

### 安装独立 Python 环境

```bash
cd ~/Go2-Studio
python3.11 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links=external/workstation --require-hashes -r requirements-workstation.lock
.venv/bin/python -m pip check
python3.11 -m venv sec_voice/.venv
sec_voice/.venv/bin/python -m pip install --no-index --find-links=external/voice --require-hashes -r requirements-voice.lock
sec_voice/.venv/bin/python -m pip check
mkdir -p sec_voice/voices
.venv/bin/python ops/assets.py workstation "$HOME/Go2-Studio/external/Go2-Follow-Jetson-ARM64-compact.zip"
```

将经授权取得的 `zh_CN-huayan-medium.onnx` 和 `zh_CN-huayan-medium.onnx.json` 放入 `sec_voice/voices/`。语音服务按这个名称启动 Piper。工作站模型提取命令只写入 `_person_runtime/osnet_x0_25_msmt17.onnx`。

### 生成本机配置

```bash
read -rp 'Jetson IPv4 > ' GO2_IP
read -rp 'D435i serial > ' GO2_SERIAL
.venv/bin/python ops/configure.py --ip "$GO2_IP" --serial "$GO2_SERIAL"
```

程序从三个 `config.example.json` 创建工作台、语音和巡检的本机配置，从 `config/vlm_config.example.yaml` 创建巡检模型配置，在 `sec_console/data` 中生成本地访问令牌、SSH 别名与服务定义。它保留已有配置，拒绝覆盖内容不一致的服务定义。相机序列号或安装路径变更时，应先备份并核对已生成文件。工作台默认监听本机回环地址。

1. 将脚本打印的 `Include /实际绝对路径/sec_console/data/link/ssh_config` 加到工作站 `~/.ssh/config` 顶部，位于其他 `Host` 规则之前。排查重名的 `sec-go2` 配置。
2. 由设备管理员为工作站开通到 Jetson 普通账号的密钥登录，在核对设备指纹后按别名 `sec-go2` 登记可信主机。配置使用 `HostKeyAlias sec-go2` 和严格主机校验。下列检查失败时先检查身份与连通性，保留校验设置。
3. 仅在机器人无任务时通过工作台连接页更换地址。服务会验证目标机，然后重启工作站服务，已有任务不应因更换地址被再次下发。

```bash
ssh -G sec-go2 | grep -E '^(hostname|user|hostkeyalias) '
ssh -o BatchMode=yes sec-go2 'test -d /home/unitree/nav_thesis_sec/slam2d_ws && test -S /home/unitree/nav_thesis_sec/person_runtime/observer.sock'
mkdir -p ~/.config/systemd/user
cp -n sec_console/data/systemd/go2-* ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user start go2-workstation.target
systemctl --user list-units 'go2-*'
```

在工作站本机查看 `sec_console/data/server.json`，通过其中的 `url` 进入主工作台。该链接包含访问令牌，不要发到群聊、工单或仓库。配置里使用的服务端口如下。

| 端口 | 服务 | 用途 |
| --- | --- | --- |
| 8902 | go2-console | 主页面、地图、导航、运行日志、`/follow` |
| 8903 | go2-camera | Go2 内置摄像头 |
| 8904、8906 | go2-voice、Piper | 语音管理与本机合成 |
| 8905 | go2-inspection | 巡检规则与记录 |
| 8910 | go2-person | 访客登记、接待和引导 |
| 8912 | go2-lidar | 机载雷达点云显示 |
| 8918 | go2-temperature | 电机温度本机监控页 `http://127.0.0.1:8918/` |

语音试播前先确认 Jetson 的 ALSA 声卡名称和实际音量。现有接收端使用 `plughw:MCP01,0`，换声卡需适配 `sec_voice/play_wav.py` 的混音器与设备。接待的识别设置和巡检设置分别维护云服务配置。只在获得相应权限后录入服务地址、模型名和密钥。

## 4. 人物跟随的安装方向

本版从主工作台的「人物跟随」进入。相机处于后置状态时可继续验收接待和引导，**禁止让跟随控制器按朝前相机的几何参数驱动机身**。

1. 终止接待、引导、巡航和导航，确认相机已释放。将 D435i 水平固定朝前，测量相机相对机身的外参。当前模板前移约 0.30 米，实际装配需复核。
2. 在 Jetson 执行下列命令。安装后运动默认关闭。

```bash
cd ~/Go2-Follow
bash check.sh
robot/python/bin/python3 -E -s -B tools/list_cameras.py
robot/python/bin/python3 -E -s -B tools/setup_camera.py --serial "$GO2_SERIAL"
```

3. 在工作台启动观察并选人。只检查彩色、深度、身份和测距。停止观察、确认无活动会话后，在 Jetson 执行 `robot/python/bin/python3 -E -s -B tools/setup_camera.py --bind` 以核对本机相机内参。该步骤可能需要本机 C 编译器。
4. 要开展运动验收，按运行包内 `README_先看这里.md` 的相机绑定流程采集新会话，复核外参、机身运动权限、遥控停止和场地后再由现场操作员显式开放运动。首次静止检查不得跳过。更换到后置方向前须退出跟随并关闭运动授权。

## 5. 定位问题与回退

| 现象 | 建议优先检查 |
| --- | --- |
| 工作台显示掉线 | 本机 SSH 别名、可信指纹、路由、目标 IP 与用户服务状态 |
| 相机超时 | 物理安装方向、序列号、USB、相机是否被另一任务占用、`observer.sock` 和机载原生库 |
| 绿框存在但引导等待 | 检查同一任务下的身份绑定、测距质量、观测时间戳与机载 `guest_evidence.json` |
| 雷达与墙线不符 | 先停止运动，对照当前地图、初始位姿、静止扫描与里程计，确认后再重定位 |
| 听不到语音 | `sec_voice/data/piper.log`、音色文件、声卡名称、音量及 SSH 传输 |
| 重连后未继续 | 核对本次启动编号、任务状态、授权有效期和实际停止原因，禁止盲目重复部署 |

现场回退时，先使用任务停止流程，确认机器狗已停止并由现场操作员接管。然后分别停止工作站的 `systemctl --user stop go2-workstation.target` 和 Jetson 的 `systemctl --user stop go2-observer.service`。保存诊断记录，按整套版本恢复程序、服务定义、配置与兼容数据，执行 `systemctl --user daemon-reload` 后先核对只读状态。关闭网页或服务本身不能代替现场停止操作。
