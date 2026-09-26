#!/usr/bin/env bash
# Start Point-LIO (minimal) + pose bridge for go2_deploy nav.
# Run ON the Jetson after autonomy_stack_go2 is built.
#
# Prerequisites (once):
#   1) ~/autonomy_stack_go2  colcon-built (point_lio_unilidar)
#   2) unitree ROS2 DDS sees /utlidar/cloud and /utlidar/imu
#   3) Optional once: imu calib → ~/Desktop/imu_calib_data.yaml
#
# Then:
#   bash scripts/start_pointlio_slam.sh
#
# Nav logs pose=slam when /tmp/go2_slam_pose.json is fresh.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STACK="${GO2_AUTONOMY_STACK:-$HOME/autonomy_stack_go2}"
OUT="${GO2_SLAM_POSE_FILE:-/tmp/go2_slam_pose.json}"
LOG_DIR="${GO2_SLAM_LOG_DIR:-/tmp/go2_slam_logs}"
mkdir -p "$LOG_DIR"

if [[ ! -f /opt/ros/foxy/setup.bash ]]; then
  echo "Need ROS2 Foxy on Jetson (/opt/ros/foxy)." >&2
  exit 1
fi

# ROS setup scripts unset variables; tolerate under set -u
set +u
# shellcheck disable=SC1091
source /opt/ros/foxy/setup.bash

if [[ -f "$HOME/cyclonedds_ws/install/setup.bash" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/cyclonedds_ws/install/setup.bash"
fi

for f in \
  "$HOME/unitree_ros2/setup.sh" \
  "$HOME/unitree_ros2/cyclonedds_ws/install/setup.bash" \
  /unitree_ros2/setup.sh
do
  if [[ -f "$f" ]]; then
    # shellcheck disable=SC1090
    source "$f"
    echo "[slam] sourced $f"
    break
  fi
done

if [[ ! -f "$STACK/install/setup.bash" ]]; then
  echo "[slam] missing $STACK/install/setup.bash" >&2
  echo "       Copy autonomy_stack_go2 to Jetson and colcon build." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$STACK/install/setup.bash"
set -u

export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"

# Idempotent: stop any previous stack first
bash "$ROOT/scripts/stop_pointlio_slam.sh" >/dev/null 2>&1 || true

echo "[slam] checking /utlidar topics (need cloud + imu)..."
if ! timeout 5 ros2 topic list 2>/dev/null | grep -q '/utlidar/cloud'; then
  echo "[slam] WARN: /utlidar/cloud not listed yet. Point-LIO may wait." >&2
fi

PARAM_FILE="$ROOT/params/pointlio_utlidar_real.yaml"
if [[ ! -f "$PARAM_FILE" ]]; then
  PARAM_FILE="$(ros2 pkg prefix point_lio_unilidar)/share/point_lio_unilidar/config/utlidar.yaml"
fi

# Prefer lite transform (no transforms3d/pcl_ros). Fall back to package node if present.
LITE="$ROOT/scripts/transform_sensors_lite.py"
if [[ -f "$LITE" ]]; then
  echo "[slam] launching transform_sensors_lite"
  nohup python3 "$LITE" >"$LOG_DIR/transform_sensors.log" 2>&1 &
  echo $! >"$LOG_DIR/transform_sensors.pid"
else
  echo "[slam] launching transform_sensors (package)"
  nohup ros2 run transform_sensors transform_everything \
    >"$LOG_DIR/transform_sensors.log" 2>&1 &
  echo $! >"$LOG_DIR/transform_sensors.pid"
fi

echo "[slam] launching pointlio_mapping"
nohup ros2 run point_lio_unilidar pointlio_mapping \
  --ros-args \
  --params-file "$PARAM_FILE" \
  -p use_imu_as_input:=false \
  -p prop_at_freq_of_imu:=true \
  -p check_satu:=true \
  -p init_map_size:=10 \
  -p point_filter_num:=1 \
  -p space_down_sample:=true \
  -p filter_size_surf:=0.1 \
  -p filter_size_map:=0.1 \
  -p cube_side_length:=1000.0 \
  -p runtime_pos_log_enable:=false \
  -r /cloud_registered:=/registered_scan \
  -r /aft_mapped_to_init:=/state_estimation \
  >"$LOG_DIR/pointlio.log" 2>&1 &
echo $! >"$LOG_DIR/pointlio.pid"

sleep 2
echo "[slam] launching pose bridge → $OUT"
nohup python3 "$ROOT/scripts/slam_pose_bridge.py" --topic /state_estimation --out "$OUT" \
  >"$LOG_DIR/pose_bridge.log" 2>&1 &
echo $! >"$LOG_DIR/pose_bridge.pid"

echo "[slam] started. logs in $LOG_DIR"
echo "      stop: bash $ROOT/scripts/stop_pointlio_slam.sh"
echo "      check: cat $OUT   and go2_deploy should print pose=slam"
