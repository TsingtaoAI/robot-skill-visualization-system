# Source map

[Overview](../README.md) · [Installation](INSTALLATION.md) · [Field checks](FIELD_CHECKS.md)

The application baseline is **v1.0.0-rc.1**, commit `b8fa5862db75849bc77890b1e434a88623244916`. This compact delivery keeps the application logic and models. Packaging changes cover the Jetson archive, its installer, asset verification, manifests and handoff documentation. The top-level Chinese guide is `README.zh-CN.md`. The delivery has no Git history or configured remote.

## Mapping and navigation

| ID | Capability | Code to read first |
| --- | --- | --- |
| 01 | Build and save a 2D LiDAR map | [Live mapping](../sec_slam2d/live_map.py) and [session save](../sec_slam2d/save_live_session.py) |
| 02 | Extend a saved map with its pose graph | [Resume request](../sec_console/resume.py) and [alignment](../sec_slam2d/resume_localization.py) |
| 03 | Manage map versions and edit occupancy data | [Map storage](../sec_console/persistence/maps.py) and [editor](../sec_console/map_editing.py) |
| 04 | Place waypoints and set headings | [Waypoint editor](../sec_console/web/waypoints.js) and [heading control](../sec_console/web/waypoint-heading.js) |
| 05 | Localize and recover a pose on a saved map | [AMCL parameters](../sec_slam2d/amcl_support.py) and [localization checks](../sec_slam2d/localization_guard.py) |
| 06 | Plan and navigate to a single goal | [Navigation service](../sec_console/navigation.py) and [Nav2 configuration](../sec_slam2d/nav_config.py) |
| 07 | Execute an ordered patrol | [Patrol state](../sec_slam2d/nav_patrol.py) and [arrivals](../sec_slam2d/nav_arrival.py) |
| 08 | Respond to obstacles and recover from interrupted progress | [Progress monitoring](../sec_slam2d/nav_progress.py) and [recovery](../sec_slam2d/nav_recovery.py) |
| 09 | Check motion permissions and deliver stop requests | [Mode checks](../sec_console/motion_preflight.py), [velocity handling](../sec_slam2d/nav_velocity.py) and [movement interface](../sec_slam2d/nav_gate.py) |

The [navigation runtime](../sec_slam2d/nav_runtime.py) coordinates the navigation processes on the Jetson. The global planner uses NavFn in A* mode. DWB evaluates candidate local velocities. The map editor's dashed line connects waypoints in the requested order. Actual path planning uses the map and current robot pose.

## People, missions and supervision

| ID | Capability | Code to read first |
| --- | --- | --- |
| 10 | Register a visitor and manage reference images | [Enrollment](../sec_person/enrollment.py) |
| 11 | Detect people and confirm the intended guest | [YOLO detector](../sec_person/robot/detector.hpp), [identity association](../sec_person/identity_assist.py), [Qwen review](../sec_person/qwen_review.py) and [onboard tracking](../sec_person/onboard_tracking.py) |
| 12 | Drive to the waiting point, greet and turn | [Reception task](../sec_follow/reception_task.py) and [turn controller](../sec_follow/turn.py) |
| 13 | Guide a guest through several destinations | [Guidance](../sec_follow/guidance.py), [guest evidence](../sec_slam2d/onboard_guest.py) and [observation timing](../sec_common/guidance_policy.py) |
| 14 | Inspect a waypoint and retain observations | [Inspection service](../sec_inspection/service.py) and [vision client](../sec_inspection/vlm_client.py) |
| 15 | Synthesize and play announcements | [Voice service](../sec_voice/service.py), [introductions](../sec_voice/introductions.py) and [speaker receiver](../sec_voice/play_wav.py) |
| 16 | Operate the console, view live LiDAR, review logs and check battery and motor temperatures | [Console](../sec_console/app.py), [LiDAR](../sec_lidar/app.py), [logs](../sec_console/runtime_logs.py) and [temperature](../telemetry/monitor.py) |
| 17 | Execute onboard tasks and handle changes in connectivity | [Heartbeat relay](../sec_console/heartbeat.py), [connection settings](../sec_console/connection.py) and [network recovery](../sec_slam2d/nav_network_recovery.py) |
| 18 | Follow a selected person with the D435i facing forward | [Console adapter](../sec_console/trajectory_observation.py), [session owner](../follower/robot/trajectory_control.py), [runtime](../follower/robot/run_paper_follow.py) and [controller](../follower/robot/control.py) |

## Two paths through the code

**Visitor guidance.** Start at `sec_follow/reception_task.py`. This code coordinates the waiting point, front-camera review, greeting and turn. The rear observer then associates the guest with a local track. The onboard navigation process consumes fresh observations for the active task. The shared observation period is one second and the short identity memory is two seconds. Remembering an identity does not renew permission to move.

**Person following.** Start at `sec_console/trajectory_observation.py`. The console forwards a session and selected track to the Jetson. The controller uses aligned RGB-D observations, a short constant-velocity prediction, image-based visual servoing and nonlinear model predictive control. The delivered native solver is built with acados. The controller needs no prebuilt map. On loss of a valid target, the operator should verify the stop and reselect the intended person as needed.

## What the archives contain

- The top-level source includes the workstation, Jetson application modules, C++ workers, browser assets, validators, test fixtures and deployment tooling. The main console is in `sec_console/web/`.
- The review copy under `follower/` contains source, configuration and the original asset manifest. The deployed controller runs from `/home/unitree/Go2-Follow/robot`. Keep its binaries, models, configuration and source on the same release.
- The compact Jetson ZIP contains the application runtime, model data, generated code, vendor notices and third-party sources including OSNet and acados. Its `SHA256SUMS` covers 455 entries. Eleven shared libraries from the full runtime are available in a separate archive. The outer delivery has its own manifest.
- The compact edition retains the original dependency wheels, including the package metadata that ships with them. Use the matching lock file for each environment. Browser tests use Node.js 24 and [package-lock.json](../package-lock.json). The npm cache is separate from the Python wheels.
- Installed SDKs, firmware, drivers, ROS packages, voice model files and site configuration come from the target installation. The handoff targets this specific platform. A Jetson disk image is outside its scope.

## Ownership and handling

Use the approved distribution channel for source, models and libraries. Preserve the bundled notices and review the applicable third-party terms before redistribution. The handoff does not grant additional rights to third-party models, voices, drivers or SDKs.

The cloud review clients can transmit visitor reference images, current crops, inspection photos and task context to the configured service. Record what has been authorized for this site. Store real images, maps, tokens and operating logs in the site's restricted data store. Keep them out of any redistributed delivery folder.
