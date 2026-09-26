#!/usr/bin/env bash
# 一个终端：FunASR 听写 + DeepSeek V4.1 Flash 发令（不经 Cursor）。
# Usage:
#   bash scripts/start_voice_agent.sh sim
#   bash scripts/start_voice_agent.sh real              # 真机：USB 麦 + SSH 长连接直发狗
#   bash scripts/start_voice_agent.sh text '往前走一米'
#   bash scripts/start_voice_agent.sh text --remote '往前走一米'   # 真机不录音自测
#   bash scripts/start_voice_agent.sh text --dry-run '走出正弦足迹'
#   bash scripts/start_voice_agent.sh --self-test
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${ROOT}/scripts/usb_audio.sh"

if [[ -f "${ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ROOT}/.env"
  set +a
fi
if [[ -f "${ROOT}/.env.local" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ROOT}/.env.local"
  set +a
fi

if [[ -x "${ROOT}/.venv-voice/bin/python" ]]; then
  PY="${ROOT}/.venv-voice/bin/python"
else
  PY="${PYTHON:-python3}"
fi
export PYTHONUNBUFFERED=1

if [[ "${1:-}" == "--self-test" ]]; then
  exec "${PY}" "${ROOT}/scripts/deepseek_brain.py" --self-test
fi

MODE="${1:-sim}"
shift || true

GENESIS="$(cd "${ROOT}/.." && pwd)"
HELPER="${GO2_AGENT_CMD_SH:-${GENESIS}/go2_agent_cmd.sh}"
export GO2_AGENT_CMD_SH="${HELPER}"

enable_remote() {
  if [[ ! -f "${HELPER}" ]]; then
    echo "WARN: 找不到 ${HELPER}，真机命令无法直发狗" >&2
    return 1
  fi
  bash "${HELPER}" mux-start
  export GO2_AGENT_REMOTE=1
}

detect_dog_link() {
  if [[ -z "${GO2_NET_IFACE:-}" ]]; then
    GO2_NET_IFACE="$(ip -4 -o addr show 2>/dev/null | awk '/ inet 192\.168\.123\./ {print $2; exit}')"
  fi
  if [[ -z "${GO2_JETSON_HOST:-}" ]]; then
    if ping -c 1 -W 1 192.168.123.18 >/dev/null 2>&1; then
      GO2_JETSON_HOST=192.168.123.18
    elif ping -c 1 -W 1 192.168.1.101 >/dev/null 2>&1; then
      GO2_JETSON_HOST=192.168.1.101
    elif [[ -n "${GO2_NET_IFACE}" ]]; then
      GO2_JETSON_HOST=192.168.123.18
    fi
  fi
  [[ -n "${GO2_NET_IFACE:-}" ]] && export GO2_NET_IFACE
  [[ -n "${GO2_JETSON_HOST:-}" ]] && export GO2_JETSON_HOST
  if [[ -n "${GO2_JETSON_HOST:-}" ]]; then
    echo "[voice] jetson=${GO2_JETSON_HOST} iface=${GO2_NET_IFACE:-none}"
  fi
}

if [[ "${MODE}" == "real" ]]; then
  detect_dog_link
  enable_remote
elif [[ "${MODE}" == "text" ]]; then
  has_remote=0
  has_dry=0
  filtered=()
  for a in "$@"; do
    case "${a}" in
      --remote) has_remote=1 ;;
      --dry-run) has_dry=1; filtered+=("${a}") ;;
      *) filtered+=("${a}") ;;
    esac
  done
  if [[ ${#filtered[@]} -gt 0 ]]; then
    set -- "${filtered[@]}"
  else
    set --
  fi
  if [[ "${has_dry}" == "0" && "${has_remote}" == "1" ]]; then
    enable_remote
  fi
fi

exec "${PY}" "${ROOT}/scripts/voice_agent.py" "${MODE}" "$@"
