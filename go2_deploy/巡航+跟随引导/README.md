# ![Go2 Studio - Indoor navigation, visitor guidance and person following on Unitree Go2](docs/figures/cover.svg)

**Go2 Studio** lets an operator map an indoor space, plan a patrol, inspect a waypoint or guide a visitor through a sequence of stops. In a separate mode, the robot follows a person selected in the camera view. The operator works from an Ubuntu computer. The Jetson Orin Nano 8GB aboard the Go2 runs perception and motion control.

## Go2 机器狗技能仿真平台

**TsingtaoAI Go2** 是一款运行于浏览器的具身智能仿真交互平台，面向机器人算法研发与技能验证场景。平台支持四足机器人导航建图、运动遥控、步态切换和参数调节，并提供仿真与真机动作对照，帮助研发人员直观观察机器人运动状态与算法执行效果。可视化交互降低了仿真调试的操作门槛，让机器人技能演示与验证过程更加直观。

![TsingtaoAI Go2 机器狗技能可视化演示平台](docs/media/go2-simulation-cover.png)

- [观看 Go2 机器狗技能仿真演示视频](https://github.com/TsingtaoAI/go2/releases/download/go2-studio-media-v1.0.0/go2-studio-demo.mp4)
- [阅读 Go2 机器狗技能仿真简介](docs/media/go2-simulation-overview.pdf)
- [访问 Go2 仿真平台](https://go2.tsingtaoai.com)

**Release candidate v1.0.0-rc.1** · Compact edition · 18 capabilities · English documentation · Chinese operator interface

[Illustrated guide](START_HERE.html) · [Five-page PDF](Go2-Studio-Field-Guide.pdf) · [Installation](docs/INSTALLATION.md) · [Source map](docs/SOURCE_MAP.md) · [Field checks](docs/FIELD_CHECKS.md) · [中文说明](README.zh-CN.md)

> **Before moving the robot**  
> The current software tests passed. Eleven historical checks remain unresolved, and the assembled release still needs acceptance on the target Go2. Start with a stationary check. Keep a trained operator and the physical remote on site.

## What to open first

| Your goal | Where to start |
| --- | --- |
| Review the system | Open **START_HERE.html** in a browser. It contains the English guide, figures and installation instructions. No server or robot is required. |
| Read the code | Use the [18-feature source map](docs/SOURCE_MAP.md) to find the entry point for each capability. |
| Install on a second Go2 | Check the [hardware and software baseline](docs/INSTALLATION.md) before unpacking the Jetson runtime. |
| Prepare an acceptance test | Review the [open issues and field checklist](docs/FIELD_CHECKS.md). Record observations on the actual target hardware. |

Extract the entire folder and keep its structure intact. This compact edition includes the models, prebuilt inference engines, Jetson application runtime and 35 Python wheels for the workstation and speech services. The installer uses the Jetson's system libraries by default. On a Jetson with the listed libraries, the main ZIP is all you need from this delivery. See the [installation guide](docs/INSTALLATION.md) for the optional library archive and site requirements.

To check the delivery before installation, run this command in the extracted directory with Python 3.8 or later. On Windows, use `py -3` in place of `python3`.

```bash
python3 -B ops/verify_delivery.py
```

The verifier reads the files listed in `SHA256SUMS`. It makes no network requests, installs nothing and sends no motion commands.

## From a floor plan to a patrol

![Patrol editor in the shipped Go2 Studio interface. The sample visitor centre has a map library on the left, a five-stop route in the centre and an ordered list on the right.](docs/figures/console.png)

*The screenshots in this guide use the actual application with a fictional visitor centre and simulated status data. They contain no customer maps or camera footage.*

1. **Build the map.** Start a scan, save the occupancy grid and keep the pose graph if you plan to extend the map later.
2. **Place the stops.** Give each waypoint a name and a heading. In this example the route starts at the Welcome desk and ends at the Lab entrance.
3. **Check localization.** Compare the live LiDAR returns with the walls on the saved map. A connection indicator alone cannot establish that the pose is correct.
4. **Preview the first leg.** The dashed line shows the order of the stops. Nav2 computes the path it can actually drive. Inspect that path before authorizing movement.

At selected stops the system can also capture inspection images and announce an introduction. Map revisions matter. After editing a map or its waypoints, check the saved patrol and visitor plans again.

## Choose who leads

![Visitor guidance uses a rear-facing D435i so the robot can see the guest behind it. Person following uses a forward-facing D435i so the robot can track the person ahead.](docs/figures/camera-modes.svg)

| | Visitor guidance | Person following |
| --- | --- | --- |
| Who chooses the route? | The operator selects destinations on a saved map. | The selected person leads. A saved map is optional. |
| Camera setup | The built-in front camera greets the guest. The D435i looks **backward** after the robot turns. | The D435i faces **forward** and must be calibrated in that position. |
| Motion reference | Nav2 drives toward the next waypoint. The rear tracker checks the guest's position. | The controller uses the target's image position and depth to adjust heading and forward speed. |
| Distance | The upper guest range is **4 m**. The controller also checks for excessive proximity, angle and stale observations. | The nominal target is **about 2 m** of forward camera depth. This differs from clearance to the robot's feet. |

One D435i serves both workflows. Stop the active task, confirm the robot is stationary, release the camera and check the mount before changing modes. **Never run forward following with the rear-facing installation.**

### A three-stop reception

![Reception setup showing the Welcome desk as the waiting point and Gallery A, Exhibit hall and Lab entrance as the three eligible destinations.](docs/figures/reception.png)

The map marks the waiting point in orange and eligible destinations in green. In this example, the robot waits at the **Welcome desk**. The operator registers the guest, selects **Gallery A**, **Exhibit hall** and **Lab entrance** in the required order, and deploys the task once.

After front-camera confirmation, the robot greets the guest, turns and checks the rear view. It begins guidance when the guest is confirmed and the navigation conditions are met. At each intermediate stop, it plays the introduction and continues to the next destination.

**A green box can remain visible while the robot waits.** The box indicates a tracked person. Movement also depends on recent, valid range information for that guest. A brief gap in depth can occur when the camera sees a mixture of torso and background.

## Where the software runs

![The workstation exchanges mission requests and status with the Jetson over SSH. The Jetson reads sensors and sends motion requests through Unitree SDK2. Qwen is an external service for visual review.](docs/figures/system.svg)

- **Workstation.** The browser console manages maps, waypoints, reception plans, inspection records and speech. The local services communicate with the Jetson over SSH.
- **Jetson.** SLAM Toolbox builds maps. AMCL estimates the robot's pose. Nav2 uses NavFn for global planning and DWB for local control. Person following has a separate onboard controller.
- **Robot.** Unitree SDK2 provides the interface to the Go2. LiDAR, odometry, cameras and body state supply observations.
- **Cloud access.** Qwen can review visitor images and analyse inspection photos. Workflows that require cloud confirmation need credentials and connectivity. Obtain approval before transmitting images.

A lost browser preview, an interrupted SSH connection and an expired motion authorization are separate events. Check the robot and the active task after a disconnect. Use the physical remote if control is uncertain. **Closing the browser is not an emergency stop.**

## Finding controls in the Chinese interface

| On screen | English meaning | Use |
| --- | --- | --- |
| 新建扫图 / 继续扫描这张地图 | New scan / Resume mapping | Build a map or extend one with a saved pose graph. |
| 启动地图定位 | Start localization | Check the pose against the selected map. |
| 单点导航 / 巡航任务 | Single goal / Patrol | Choose a goal or build a sequence. |
| 人物识别 / 场所与航点 | Person recognition / Site and waypoints | Open reception and configure the waiting point and stops. |
| 部署任务 | Deploy task | Starts the reception workflow and may move the robot. |
| 人物跟随 / 启动观察 | Person following / Start observation | Open the RGB-D view and select a person without starting motion. |
| 开始跟随 / 停止跟随 | Start / Stop following | Enable or stop tracking motion during a supervised test. |
| 结束观察 | End observation | Release the D435i after confirming the robot has stopped. |
| 停止当前任务 / 运行日志 | Stop current task / Runtime logs | Stop the current navigation task or review its events. |

## What has been verified

The application passed **806 current Python checks**, **18 browser test files** and a C++ depth-quality test. In an isolated Linux environment, seven workstation services started and eight read-only requests succeeded. Of the 27 following checks, 26 passed and one requires the native Jetson solver.

The [field checklist](docs/FIELD_CHECKS.md) records the 11 outstanding historical checks, the scope of the offline tests and the remaining hardware checks. Do not use these counts as evidence of field acceptance.

The delivery excludes site maps, visitor records, access keys and production logs. This edition still requires the robot's base software, compatible drivers and an authorized Chinese voice model for speech. See the [installation guide](docs/INSTALLATION.md) for the exact files and versions.
