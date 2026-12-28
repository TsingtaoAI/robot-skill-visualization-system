# Go2 建图、导航与智能接待系统

> **精简交付版**　默认使用 Jetson 已有的 CUDA 11.4、TensorRT 8.5.2、cuDNN 8.6 和 TBB。跟随程序如需 11 个私有库副本，请按[安装说明](docs/INSTALLATION.md)在首次安装前导入可选补充包。系统驱动和编译环境仍需现场提供。

**v1.0.0-rc.1 · 企业交付候选版**　适用平台为宇树 Go2、Jetson Orin Nano 8GB 和 Ubuntu 工作站。当前交付包含 18 项功能的程序和部署工具。该组合已做离线回归，仍有 11 个历史用例未通过，整机验收待完成。

[部署与迁移](docs/DEPLOYMENT.md)　·　[按功能验收及已知问题](docs/ACCEPTANCE.md)　·　[外部依赖与交付边界](docs/DEPENDENCIES.md)

## 从哪里开始

| 使用者 | 建议入口 |
| --- | --- |
| 项目负责人 | 先核对下方 18 项功能，再查看验收清单中的风险和待签字事项 |
| 开发人员 | 使用 Linux、Python 3.11 和 Node.js 24 运行离线测试，无需连接机器人 |
| 部署人员 | 准备原厂机载环境、随附模型运行包、中文语音模型和 SSH 主机指纹，按部署文档安装 |
| 现场操作员 | 从主工作台进入建图、地图、导航、巡航、接待、巡检和人物跟随。电机温度有单独的本机监控页面 |

## 功能与代码索引

| 编号 | 功能 | 本版提供的操作 | 主要实现 |
| --- | --- | --- | --- |
| 01 | 二维激光建图 | 采集雷达点云与里程计，生成栅格地图并保存位姿图 | [live_map](sec_slam2d/live_map.py) · [保存](sec_slam2d/save_live_session.py) |
| 02 | 地图续扫 | 验证历史位姿图，加载原地图继续建图 | [续扫入口](sec_console/resume.py) · [续扫定位](sec_slam2d/resume_localization.py) |
| 03 | 地图编辑管理 | 维护地图库、编辑栅格并管理地图文件 | [地图库](sec_console/persistence/maps.py) · [编辑](sec_console/map_editing.py) |
| 04 | 航点管理 | 在地图上添加航点、修改位置与朝向、组织路线 | [航点](sec_console/web/waypoints.js) · [朝向](sec_console/web/waypoint-heading.js) |
| 05 | 自主定位 | 使用静态地图、AMCL 和激光匹配，监测漂移，支持重定位 | [AMCL](sec_slam2d/amcl_support.py) · [定位状态](sec_slam2d/localization_guard.py) |
| 06 | 单点自主导航 | 选择目标、规划路径、执行到点与朝向调整 | [导航服务](sec_console/navigation.py) · [Nav2 参数](sec_slam2d/nav_config.py) |
| 07 | 多航点巡航 | 按顺序执行航点，处理到点、下一段及终止 | [巡航](sec_slam2d/nav_patrol.py) |
| 08 | 实时避障与导航恢复 | 结合局部代价地图、速度控制、进度监测与恢复流程 | [恢复](sec_slam2d/nav_recovery.py) · [进度](sec_slam2d/nav_progress.py) |
| 09 | 运动控制与保护 | 校验运动模式、运动请求时效和停止信号，向机身发送指令 | [预检](sec_console/motion_preflight.py) · [机载控制](sec_slam2d/nav_gate.py) |
| 10 | 客人信息登记 | 登记访客、维护识别参考图与接待资料 | [登记](sec_person/enrollment.py) |
| 11 | 人物检测与身份识别 | YOLO26 检测、OSNet 外观比对、目标关联和 Qwen 视觉复核 | [检测](sec_person/robot/detector.hpp) · [跟踪](sec_person/onboard_tracking.py) · [复核](sec_person/qwen_review.py) |
| 12 | 自动接待 | 前往等待点，前视确认后问候、转身，切换后视确认 | [任务](sec_follow/reception_task.py) · [转向](sec_follow/turn.py) |
| 13 | 多目的地连续引导 | 监督后方来宾距离，按目的地顺序导航、播报并继续 | [引导](sec_follow/guidance.py) · [机载观测](sec_slam2d/onboard_guest.py) |
| 14 | 智能视觉巡检 | 航点拍摄、视觉分析、记录与结果查询 | [巡检](sec_inspection/service.py) · [视觉接口](sec_inspection/vlm_client.py) |
| 15 | 智能语音播报 | 本地中文合成、试播、到点介绍、机载播放和音量设置 | [合成](sec_voice/service.py) · [播放](sec_voice/play_wav.py) |
| 16 | 综合工作台 | 地图、实时相机、三维雷达显示、电量、温度、连接与运行日志 | [工作台](sec_console/app.py) · [雷达](sec_lidar/app.py) · [温度](telemetry/monitor.py) |
| 17 | 机载自主运行与通信恢复 | 机载执行已下发任务，按任务状态处理断线、超时和重连 | [运行时](sec_slam2d/nav_runtime.py) · [网络恢复](sec_slam2d/nav_network_recovery.py) · [连接](sec_console/connection.py) |
| 18 | 人物自主跟随 | 在工作台选人，利用前置 RGB-D 测距、短时预测和图像视觉伺服计算跟随运动 | [页面](sec_console/web/follow.html) · [适配](sec_console/trajectory_observation.py) · [控制器](follower/robot/run_paper_follow.py) |

## 程序如何协作

```text
Ubuntu 工作站
    浏览器 → 主工作台 → 地图、任务、连接与日志
                   ├─ 人物登记、接待编排、巡检与语音
                   └─ SSH → Jetson 机载电脑
                              ├─ 雷达与里程计 → SLAM Toolbox / AMCL
                              ├─ Nav2 → 运动控制与保护 → Go2
                              ├─ 前视相机、D435i、推理与观测
                              └─ 独立跟随控制器 → 机载运动接口
```

- **建图与导航**使用 ROS 2 Foxy。全局路径采用 NavFn 的 A* 模式，局部控制采用 DWB。三维点云页面用于实时观察，交付的导航地图为二维栅格。
- **接待和引导**由机器狗带人走，工作站负责接待编排和服务调用。原生前相机负责迎宾，D435i 朝后观察来宾。后视暂时记住身份期间，运动仍需有效观测。
- **人物跟随**由机器狗跟人走，D435i 需要水平朝前并重新核对标定。该控制器独立于地图导航。相机朝后时禁止启用跟随运动。两个任务不能共用同一台相机同时运行。
- **通信边界**随任务而变化。机载执行、工作台操作、云端视觉复核有不同的网络依赖。断开工作台或互联网后，部分流程可能暂停或终止。重连后要核对任务和机身状态。

## 在开发机上复查

在新克隆的 Linux 目录下执行。下列命令只运行离线测试，无需相机或 Go2。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-test.txt
npm ci --ignore-scripts
npm test
.venv/bin/python ops/verify.py --suite current
.venv/bin/python ops/verify.py --suite historical
```

历史组目前会返回非零退出码。`ops/verify.py` 未给参数时会执行两组并保留失败状态。已知差异、跟随专项、深度单测和现场验收步骤见[验收文档](docs/ACCEPTANCE.md)。

## 交付内容

精简交付包包含 18 项应用源码、部署工具、配置示例、接口约定、测试、视觉模型、预编译推理引擎及工作站和语音服务的离线 Python 依赖。中文音色和机器人基础环境需按[依赖清单](docs/DEPENDENCIES.md)另行准备。现场地图、来宾照片、语音记录、操作日志、SSH 密钥和云服务令牌由接收方自行管理。
