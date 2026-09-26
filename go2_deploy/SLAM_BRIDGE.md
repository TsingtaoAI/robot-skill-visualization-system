# Point-LIO → go2_deploy 位姿桥（本地已写好，狗充电后再同步）

## 编译在哪做？

| 目标 | 在哪编 | 原因 |
|------|--------|------|
| `go2_deploy` | **必须在 Jetson 上** | PC 是 x86，狗是 aarch64；LibTorch/unitree 也是狗上那套 |
| Point-LIO（autonomy_stack） | **也在 Jetson 上** | 同样 aarch64 + 狗上已有 ROS2 Foxy |

本机只改代码 / 本机可先编 x86 做语法检查；**真正给真机用的二进制在狗上编**。  
流程：**本机改 → scp/rsync → 狗上 cmake/colcon**（成功率最高，不要指望本机编完拷二进制）。

## 架构（WTW 不动）

```
utlidar (DDS/ROS) → transform_sensors → Point-LIO
                                      → /state_estimation
                                      → slam_pose_bridge.py
                                      → /tmp/go2_slam_pose.json
                                      → NavSensors (prefer slam)
                                      → AutonomyNavPlanner → WTW cmd
```

## 本地已改文件

- `include/nav_sensors.hpp` — 读 SLAM json，优先于 sportmodestate
- `include/user_controller.hpp` / `include/param/cfg.hpp` / `params/nav_config.yaml`
- `scripts/slam_pose_bridge.py`
- `scripts/start_pointlio_slam.sh` / `stop_pointlio_slam.sh`
- `params/pointlio_utlidar_real.yaml`（`use_sim_time: false`）

## 狗连上后要做（到时再说一声）

1. scp 上述 go2_deploy 改动 → 狗上 `~/go2_deploy`，`cmake --build`  
2. rsync `autonomy_stack_go2` → `~/autonomy_stack_go2`，`colcon build`（首次较久）  
3. 确认 `ros2 topic list` 有 `/utlidar/cloud` `/utlidar/imu`  
4. （建议一次）`calibrate_imu`  
5. `bash scripts/start_pointlio_slam.sh`，再开 agent；日志应出现 `pose=slam`
