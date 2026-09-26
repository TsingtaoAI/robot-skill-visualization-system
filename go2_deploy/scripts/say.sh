#!/usr/bin/env bash
# 合成并播放一句中文。优先走常驻 HTTP（快），否则走 CLI。
# 播放：GO2_PLAY_BACKEND=robot 则 SSH 到 Jetson aplay；失败或 usb 则用电脑 USB 耳机。
# Usage:
#   bash scripts/say.sh '你好，我是机器狗。'
#   bash scripts/say.sh --no-play '只生成 wav'
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${ROOT}/scripts/usb_audio.sh"

VENV="${ROOT}/.venv-piper"
VOICE_DIR="${ROOT}/voices"
VOICE="${PIPER_VOICE:-zh_CN-huayan-medium}"
HOST="${PIPER_HOST:-127.0.0.1}"
PORT="${PIPER_PORT:-59127}"
URL="http://${HOST}:${PORT}"
OUT="${PIPER_OUT:-/tmp/go2_piper_say.wav}"
PLAY=1
BACKEND="${GO2_PLAY_BACKEND:-usb}"
JETSON_HOST="${GO2_JETSON_HOST:-192.168.123.18}"
JETSON_USER="${GO2_JETSON_USER:-unitree}"

ARGS=()
for a in "$@"; do
  if [[ "${a}" == "--no-play" ]]; then
    PLAY=0
  else
    ARGS+=("${a}")
  fi
done
if [[ ${#ARGS[@]} -eq 0 ]]; then
  echo "usage: $0 [--no-play] '要说的中文'" >&2
  exit 1
fi
TEXT="${ARGS[*]}"

if [[ ! -x "${VENV}/bin/python" ]]; then
  echo "Piper 环境不存在，先运行: bash scripts/setup_piper.sh" >&2
  exit 1
fi

synthesize_http() {
  local payload
  payload="$("${VENV}/bin/python" -c 'import json,sys; print(json.dumps({"text": sys.argv[1]}))' "${TEXT}")"
  curl -fsS --max-time 20 \
    -X POST -H 'Content-Type: application/json' \
    -d "${payload}" \
    -o "${OUT}" \
    "${URL}/synthesize"
}

synthesize_cli() {
  "${VENV}/bin/python" -m piper \
    -m "${VOICE}" \
    --data-dir "${VOICE_DIR}" \
    -f "${OUT}" \
    -- "${TEXT}"
}

play_usb() {
  if [[ -n "${GO2_PULSE_SINK:-}" ]] && command -v paplay >/dev/null 2>&1; then
    paplay --device="${GO2_PULSE_SINK}" "${OUT}"
    return 0
  fi
  if [[ -n "${GO2_PLAY_DEVICE:-}" ]] && command -v aplay >/dev/null 2>&1; then
    aplay -D "${GO2_PLAY_DEVICE}" -q "${OUT}"
    return 0
  fi
  if command -v paplay >/dev/null 2>&1; then
    paplay "${OUT}"
    return 0
  fi
  if command -v aplay >/dev/null 2>&1; then
    aplay -q "${OUT}"
    return 0
  fi
  echo "没有 paplay/aplay，wav 已生成但无法播放" >&2
  return 1
}

play_robot() {
  timeout 8 ssh -o BatchMode=yes -o ConnectTimeout=2 -o StrictHostKeyChecking=no \
    "${JETSON_USER}@${JETSON_HOST}" "aplay -q -D plughw:MCP01,0 -t wav -" < "${OUT}"
}

if curl -fsS --max-time 1 "${URL}/voices" >/dev/null 2>&1; then
  synthesize_http
else
  echo "[say] HTTP 未启动，改用 CLI（较慢）。常驻请: bash scripts/piper_server.sh start" >&2
  synthesize_cli
fi

echo "wav -> ${OUT}"
if [[ "${PLAY}" -eq 1 ]]; then
  if [[ "${BACKEND}" == "robot" ]]; then
    if play_robot; then
      echo "[say] play=robot ${JETSON_USER}@${JETSON_HOST}"
    else
      echo "[say] 真机扬声失败，改 USB 耳机" >&2
      play_usb
    fi
  else
    echo "[say] play=usb ${GO2_PLAY_DEVICE:-default} ${GO2_PULSE_SINK:-}"
    play_usb
  fi
fi
