#!/usr/bin/env bash
# 探测真机能否在狗端放音。Go2 SDK 没有 G1 那种 PlayStream。
# 只试 SSH 到 Jetson 跑 aplay；失败则调用方改用电脑 USB 耳机。
# Usage:
#   bash scripts/probe_robot_play.sh [host]
# 成功 exit 0，失败 exit 1。
set -euo pipefail
HOST="${1:-${GO2_GO2_HOST:-${GO2_JETSON_HOST:-192.168.123.18}}}"
USER="${GO2_JETSON_USER:-unitree}"
timeout 3 ssh -o BatchMode=yes -o ConnectTimeout=2 -o StrictHostKeyChecking=no \
  "${USER}@${HOST}" 'command -v aplay >/dev/null' >/dev/null 2>&1
