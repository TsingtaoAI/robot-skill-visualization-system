#!/usr/bin/env bash
# 真机听写：先试狗麦（DDS/UDP/Jetson），约 3 秒无 PCM 则回退电脑 USB 麦。
# 用法: bash scripts/listen_voice_real.sh enp2s0
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IFACE=""
if [[ $# -ge 1 && "${1}" != --* ]]; then
  IFACE="${1}"
  shift
fi
IFACE="${IFACE:-${GO2_NET_IFACE:-}}"
if [[ -z "${IFACE}" ]]; then
  echo "usage: $0 <接狗网口名> [额外 listen_voice.py 参数]" >&2
  echo "example: $0 enp2s0" >&2
  echo "网口名必须与 run_real.sh 第二个参数相同。" >&2
  exit 2
fi
exec bash "${ROOT}/scripts/listen_voice.sh" --source go2 --iface "${IFACE}" --go2-fallback-pc "$@"
