#!/usr/bin/env bash
# Stop Point-LIO + pose bridge started by start_pointlio_slam.sh
set -euo pipefail
LOG_DIR="${GO2_SLAM_LOG_DIR:-/tmp/go2_slam_logs}"

stop_pidfile() {
  local f="$1"
  [[ -f "$f" ]] || return 0
  local pid
  pid="$(cat "$f" 2>/dev/null || true)"
  if [[ -n "${pid:-}" ]] && kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null || true
    sleep 0.5
    kill -9 "$pid" 2>/dev/null || true
    echo "[slam] stopped pid $pid ($f)"
  fi
  rm -f "$f"
}

stop_pidfile "$LOG_DIR/pose_bridge.pid"
stop_pidfile "$LOG_DIR/pointlio.pid"
stop_pidfile "$LOG_DIR/transform_sensors.pid"
pkill -f 'slam_pose_bridge.py' 2>/dev/null || true
pkill -f 'pointlio_mapping' 2>/dev/null || true
pkill -f 'transform_sensors_lite.py' 2>/dev/null || true
pkill -f 'transform_everything' 2>/dev/null || true
echo "[slam] stop done"
