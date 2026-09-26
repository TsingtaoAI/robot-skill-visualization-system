#!/usr/bin/env bash
# 启动 Piper HTTP + 回执播报（旁路，不进控制环）。
# Usage:
#   bash scripts/start_audio.sh            # 仿真：USB 耳机
#   bash scripts/start_audio.sh --real     # 真机：先试 Jetson aplay，不行再用 USB
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${ROOT}/scripts/usb_audio.sh"

REAL=0
if [[ "${1:-}" == "--real" ]]; then
  REAL=1
fi

export GO2_PLAY_BACKEND="${GO2_PLAY_BACKEND:-usb}"
if [[ "${REAL}" -eq 1 ]]; then
  if bash "${ROOT}/scripts/probe_robot_play.sh"; then
    export GO2_PLAY_BACKEND="robot"
    echo "[audio] 真机放音：Jetson aplay（${GO2_JETSON_USER:-unitree}@${GO2_JETSON_HOST:-192.168.123.18}）"
  else
    export GO2_PLAY_BACKEND="usb"
    echo "[audio] 真机扬声不可用（无 Go2 PlayStream，SSH aplay 失败），改用电脑 USB 耳机"
  fi
else
  echo "[audio] 仿真放音：电脑 USB 耳机  ${GO2_PLAY_DEVICE:-default}  sink=${GO2_PULSE_SINK:-}"
fi
echo "[audio] 采集默认 USB 麦  ${GO2_VOICE_DEVICE:-default}  source=${GO2_PULSE_SOURCE:-}"

bash "${ROOT}/scripts/piper_server.sh" start

PID_FILE="${ROOT}/voices/speak_agent.pid"
if [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null; then
  echo "[audio] speak already running pid=$(cat "${PID_FILE}")"
  exit 0
fi
mkdir -p "${ROOT}/voices"
nohup bash "${ROOT}/scripts/speak_agent_results.sh" \
  >"${ROOT}/voices/speak_agent.log" 2>&1 &
echo $! > "${PID_FILE}"
echo "[audio] speak pid=$(cat "${PID_FILE}")  log=${ROOT}/voices/speak_agent.log"
