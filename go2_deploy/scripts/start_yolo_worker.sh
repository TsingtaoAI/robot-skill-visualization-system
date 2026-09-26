#!/usr/bin/env bash
# 把 YOLO-World 常驻到副卡 cuda:1，避免每次找物重新加载。
# Usage:
#   bash scripts/start_yolo_worker.sh start|stop|status|restart
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${ROOT}/.venv_vision"
PID_FILE="${ROOT}/voices/yolo_worker.pid"
LOG_FILE="${ROOT}/voices/yolo_worker.log"
SOCK="${GO2_YOLO_SOCK:-/tmp/go2_yolo.sock}"

is_up() {
  [[ -S "${SOCK}" ]]
}

pid_running() {
  [[ -f "${PID_FILE}" ]] && kill -0 "$(cat "${PID_FILE}")" 2>/dev/null
}

cmd_status() {
  if is_up && pid_running; then
    echo "running  sock=${SOCK}  pid=$(cat "${PID_FILE}")"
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
  rm -f "${PID_FILE}" "${SOCK}"
  echo "stopped"
}

cmd_start() {
  if is_up && pid_running; then
    echo "already running pid=$(cat "${PID_FILE}")"
    return 0
  fi
  if [[ ! -x "${VENV}/bin/python" ]]; then
    echo "缺少 ${VENV}，找物时会在主流程里临时加载 YOLO" >&2
    return 0
  fi
  mkdir -p "${ROOT}/voices"
  rm -f "${SOCK}"
  nohup "${VENV}/bin/python" -u "${ROOT}/vision/yolo_worker.py" \
    >"${LOG_FILE}" 2>&1 &
  echo $! > "${PID_FILE}"
  echo "starting pid=$(cat "${PID_FILE}")  log=${LOG_FILE}  sock=${SOCK}"
}

cmd="${1:-start}"
case "${cmd}" in
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart) cmd_stop; cmd_start ;;
  status) cmd_status ;;
  *) echo "usage: $0 start|stop|status|restart" >&2; exit 1 ;;
esac
