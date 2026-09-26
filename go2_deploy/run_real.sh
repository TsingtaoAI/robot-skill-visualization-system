#!/usr/bin/env bash
# Real-robot launch (tomorrow). Requires ethernet interface name.
# Usage:
#   bash run_real.sh wtw eth0
#   bash run_real.sh ts eth0
#   bash run_real.sh nav eth0
#   bash run_real.sh handstand eth0
#   bash run_real.sh legstand eth0
#   bash run_real.sh legstand_timed eth0
#   bash run_real.sh handstand_timed eth0
#   bash run_real.sh turn eth0
#   bash run_real.sh backflip eth0
#   bash run_real.sh backflip_double eth0
#   bash run_real.sh trot eth0
#   bash run_real.sh walk_jump eth0
#   bash run_real.sh spring_jump eth0
#   bash run_real.sh run eth0
#   bash run_real.sh run_250 eth0
#   bash run_real.sh hop eth0
#   bash run_real.sh agent eth0
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
CTRL="${1:-}"
IFACE="${2:-}"
CTRL_BIN="${ROOT}/build/go2_deploy"

# Unitree SDK bundles its own CycloneDDS in ~/unitree_robotics/lib; it MUST win
# over /usr/local/lib (old libddsc there causes "free(): invalid pointer" abort).
if [ -d /home/unitree/unitree_robotics/lib ]; then
  export LD_LIBRARY_PATH="/home/unitree/unitree_robotics/lib:${LD_LIBRARY_PATH:-}"
fi

if [[ -z "${CTRL}" || -z "${IFACE}" ]]; then
  echo "Usage: bash run_real.sh <wtw|ts|simple_rl|nav|handstand|legstand|legstand_timed|handstand_timed|turn|backflip|backflip_double|trot|walk_jump|spring_jump|run|run_250|hop|agent> <ethernet_name>"
  echo "Example: bash run_real.sh wtw eth0"
  echo "         bash run_real.sh agent enp2s0"
  echo
  echo "Find interface with: ifconfig"
  exit 1
fi

case "${CTRL}" in
  wtw|ts|simple_rl|nav|handstand|legstand|legstand_timed|handstand_timed|turn|backflip|backflip_double|trot|walk_jump|spring_jump|run|run_250|hop|agent) ;;
  jump|jump_high)
    echo "Refused: ${CTRL} is disabled. Use hop (in-place bounce) or walk_jump (directional)."
    exit 1
    ;;
  *) echo "Unknown controller: ${CTRL}"; exit 1 ;;
esac

if [[ ! -x "${CTRL_BIN}" ]]; then
  echo "Missing controller: ${CTRL_BIN}"
  exit 1
fi

echo "!!! REAL ROBOT mode on interface: ${IFACE}"
echo "    Make sure: leash / e-stop / clear space"
echo "    Joystick: L1+R1=Sit  L1+R2=Stand  L1+A=Ctrl  L1+Y=soft damp  L1+B=stiff lock"
echo "    Guide: ${ROOT}/REAL_DEPLOY.md"
if [[ "${CTRL}" == "nav" ]]; then
  echo "    Nav: seed_static_map off; auto goal = 2.5m ahead; utlidar; local odom if sportmodestate gone"
  echo "    Nav keys: after Ctrl tap B (no L1) to start/stop; watch for [nav] goal / START"
fi
if [[ "${CTRL}" == "agent" ]]; then
  echo "    Agent: 手柄 START→Sit→Stand→Ctrl 后等 JSON"
  echo "    语音: bash scripts/start_voice_agent.sh real ${IFACE}"
  echo "         （先试狗麦，无 PCM 则 USB 麦；播报先试 Jetson，不行也用 USB 耳机）"
  echo "    急停 L1+Y。详见 音频输出说明.md"
  bash "${ROOT}/scripts/start_audio.sh" --real
  AUDIO_STARTED=1
fi
cleanup() {
  if [[ "${AUDIO_STARTED:-0}" -eq 1 ]]; then
    bash "${ROOT}/scripts/stop_audio.sh" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM
cd "$(dirname "${CTRL_BIN}")"
"${CTRL_BIN}" "${CTRL}" "${IFACE}"
