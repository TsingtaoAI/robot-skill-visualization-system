#!/usr/bin/env bash
# 停 Piper HTTP 与回执播报。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PID_FILE="${ROOT}/voices/speak_agent.pid"
if [[ -f "${PID_FILE}" ]]; then
  pid="$(cat "${PID_FILE}")"
  if kill -0 "${pid}" 2>/dev/null; then
    kill "${pid}" 2>/dev/null || true
    sleep 0.2
    kill -9 "${pid}" 2>/dev/null || true
  fi
  rm -f "${PID_FILE}"
fi
pkill -f "speak_agent_results.sh" 2>/dev/null || true
bash "${ROOT}/scripts/piper_server.sh" stop
echo "[audio] stopped"
