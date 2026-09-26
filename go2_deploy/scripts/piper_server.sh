#!/usr/bin/env bash
# 常驻 Piper HTTP 服务（模型只加载一次）。独立进程，不进入 50Hz 控制环。
# Usage:
#   bash scripts/piper_server.sh start|stop|status|restart
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${ROOT}/.venv-piper"
VOICE_DIR="${ROOT}/voices"
VOICE="${PIPER_VOICE:-zh_CN-huayan-medium}"
HOST="${PIPER_HOST:-127.0.0.1}"
PORT="${PIPER_PORT:-59127}"
PID_FILE="${PIPER_PID_FILE:-${VOICE_DIR}/piper_http.pid}"
LOG_FILE="${PIPER_LOG_FILE:-${VOICE_DIR}/piper_http.log}"
URL="http://${HOST}:${PORT}"

need_venv() {
  if [[ ! -x "${VENV}/bin/python" ]]; then
    echo "Piper 环境不存在，先运行: bash scripts/setup_piper.sh" >&2
    exit 1
  fi
}

is_up() {
  curl -fsS --max-time 1 "${URL}/voices" >/dev/null 2>&1
}

pid_running() {
  [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null
}

cmd_status() {
  if is_up; then
    echo "running  ${URL}  pid=$(cat "${PID_FILE}" 2>/dev/null || echo '?')"
    return 0
  fi
  if pid_running; then
    echo "starting pid=$(cat "${PID_FILE}")  log=${LOG_FILE}"
    return 0
  fi
  echo "stopped"
  return 1
}

cmd_stop() {
  if pid_running; then
    kill "$(cat "${PID_FILE}")" 2>/dev/null || true
    sleep 0.3
  fi
  rm -f "${PID_FILE}"
  echo "stopped"
}

cmd_start() {
  need_venv
  mkdir -p "${VOICE_DIR}"
  if is_up; then
    echo "already running  ${URL}"
    return 0
  fi
  if pid_running; then
    echo "already starting pid=$(cat "${PID_FILE}")  log=${LOG_FILE}"
    return 0
  fi
  if [[ ! -f "${VOICE_DIR}/${VOICE}.onnx" ]]; then
    echo "缺少音色 ${VOICE_DIR}/${VOICE}.onnx ，先运行: bash scripts/setup_piper.sh" >&2
    exit 1
  fi
  nohup "${VENV}/bin/python" -m piper.http_server \
    -m "${VOICE}" \
    --data-dir "${VOICE_DIR}" \
    --host "${HOST}" \
    --port "${PORT}" \
    >"${LOG_FILE}" 2>&1 &
  echo $! > "${PID_FILE}"
  for _ in $(seq 1 40); do
    if is_up; then
      echo "started  ${URL}  pid=$(cat "${PID_FILE}")"
      echo "log      ${LOG_FILE}"
      return 0
    fi
    sleep 0.25
  done
  echo "启动超时，看日志: ${LOG_FILE}" >&2
  tail -n 40 "${LOG_FILE}" >&2 || true
  exit 1
}

case "${1:-start}" in
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart) cmd_stop; cmd_start ;;
  status) cmd_status ;;
  *)
    echo "usage: $0 start|stop|status|restart" >&2
    exit 1
    ;;
esac
