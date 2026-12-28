# 依赖、版本和交付边界

> **精简交付版**　默认使用 Jetson 已有的 CUDA 11.4、TensorRT 8.5.2、cuDNN 8.6 和 TBB。跟随程序如需 11 个私有库副本，请按[安装说明](INSTALLATION.md)在首次安装前导入可选补充包。系统驱动和编译环境仍需现场提供。

## 接收材料

| 材料 | 来源与用途 | 是否在本 Git 版本内 |
| --- | --- | --- |
| 工作台、机载应用和跟随源码 | 用于审查、开发及按目标机编译。仓库保留一套工作台和一个跟随入口 | 是 |
| 配置、测试和接口约定 | [配置生成器](../ops/configure.py)、[服务接口](../contracts/SEC_PROTOCOLS.txt)、[宇树接口](../contracts/UNITREE_INTERFACES.txt)、[运动约定](../engineering/unitree_contract.json) | 是 |
| 工作站依赖清单 | [工作站锁文件](../requirements-workstation.lock)、[语音锁文件](../requirements-voice.lock)、[网页测试依赖](../package-lock.json) | 提供 35 个 Python 离线安装包，网页测试依赖单独准备 |
| 跟随与共用视觉模型 | `Go2-Follow-Jetson-ARM64-compact.zip`。包含 YOLO26n、OSNet、FP16 引擎、跟随私有 Python 环境、原生库及求解器 | 精简版随附，目录含[校验清单](../follower/SHA256SUMS) |
| 中文 TTS | `zh_CN-huayan-medium.onnx` 及同名 `.onnx.json`，由接收方按授权取得 | 否 |
| 机器人基础环境 | JetPack、Tegra 驱动、ROS 2、Nav2、Unitree SDK、RealSense、ALSA 等 | 由目标机提供 |
| 私密与现场数据 | SSH 登录身份、设备地址、相机序列号、API Key、已保存地图和航点、来宾档案与现场图像 | 按部署环境配置或单独受控迁移 |

## 外部运行包基线

- 文件大小为 500,265,154 字节，SHA-256 为 `b880b4de97bc221ecc3901b241ea0a0c560016f9d4fde5e2248d60d45a24a29a`。
- `ops/assets.py check` 检查压缩包摘要、内嵌校验清单和与本仓库共有的文件。`jetson` 模式逐项核对解出文件，`workstation` 模式只取登记所需的 ONNX 模型。已有目标目录或内容冲突时停止，避免覆盖已有部署。
- 该包包含 455 个有摘要的文件条目。安装后可能因为相机标定更新部分文件，已运行的部署按包内 `check.sh` 复查。若修改跟随源码，需按新的受控构建更新原包、清单和安装器中的摘要。
- `follower/` 保存对应的跟随源码和版本清单。当前工作台通过 `trajectory_control.py` 调用 `run_paper_follow.py`。部分支持模块被原包共享，交付入口以本版工作台为准。仓库目录不会自动覆盖已安装的外部包。
- 运行包提供指定 Jetson 平台的跟随环境，并为接待程序提供模型。建图导航系统依赖和中文音色另行准备。

## 基础环境核对

| 位置 | 基线与接口 |
| --- | --- |
| 工作站 | Linux x86_64，Python 3.11、venv、OpenSSH 客户端、systemd 用户会话。Node.js 24 仅用于网页测试 |
| 工作站依赖 | NumPy、SciPy、Pillow、PyYAML、ONNX Runtime 等。直接依赖见 [requirements.txt](../requirements.txt)，复现安装优先使用带哈希的锁文件 |
| 语音进程 | 独立虚拟环境，Piper TTS 1.8.0、Flask 3.1.3。历史环境信息见 [dependencies.json](../sec_voice/dependencies.json)，本次安装记录以锁文件为准 |
| 机载系统 | Orin Nano 8GB，Ubuntu 20.04 aarch64，L4T 35.3.1，系统 Python 3.8、glibc 2.31，CUDA 11.4、TensorRT 8.5.2、cuDNN 8.6。跟随包另有私有 Python |
| 机载编译与感知 | GCC/G++、pkg-config、OpenCV 4、librealsense2、CUDA、TensorRT 开发头文件与库。系统 Python 需有 NumPy、SciPy、PyYAML、OpenCV、ROS Python 消息支持 |
| 中间件 | ROS 2 Foxy，`rmw_cyclonedds_cpp`、Cyclone DDS 工作空间、`pointcloud_to_laserscan`、`slam_toolbox`、Nav2 的 AMCL、planner、controller、recoveries、NavFn、DWB、costmap 和生命周期支持 |
| 机身 | 匹配固件的 Unitree SDK2 C++ 与 `unitree_sdk2py`，实际机身网卡 `eth0`，DDS 域 0。建图导航内部使用本地 ROS 域 164 |
| 外设 | Go2 内置前相机、雷达、D435i、USB 扬声器，ALSA 的 `aplay` 与 `amixer`。需要允许当前账号访问相关设备 |

机载代码沿用 `/opt/ros/foxy`、`/home/unitree/cyclonedds_ws/install`、`/home/unitree/nav_thesis_sec` 和 `/home/unitree/Go2-Follow`。换系统版本、架构或账号，需要逐项检查路径、原生 ABI、引擎与相机标定。不要将工作站的依赖锁用于 Jetson 系统 Python。

## 外部服务与数据

人物复核和巡检为独立配置。前者使用兼容模式的视觉接口，后者会在配置的原生 API 根地址后拼接多模态服务路径。模型标识以企业实际开通的视觉模型为准。示例不含密钥，未联网或无服务权限时，云端确认及分析不能完成。

模型调用可能发送参考图、当前人物裁剪、现场照片和上下文。先确认企业的数据处理范围，限制可访问工作站账号，建立留存及删除流程。上传源码前运行 `python3 ops/check_tree.py`，人工复核新增配置和测试样本。该工具只检查已暂存文件名及常见敏感文本模式。

## 第三方材料

原包涉及宇树 SDK、RealSense、NVIDIA 运行库、YOLO、OSNet、ACADOS、HPIPM、BLASFEO、CasADi 生成代码、开源 Python 包及其他依赖。语音模型与 TTS 软件需分别核实来源。保留原有版权和许可文本，转交二进制、权重或第三方源码前由项目方核对实际的使用及再分发授权。本版本未替项目方选择开源许可证。
