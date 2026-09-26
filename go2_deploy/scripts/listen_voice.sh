#!/usr/bin/env bash
# 仿真语音听写入口。默认 USB 麦（不是板载 Analog）。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${ROOT}/scripts/usb_audio.sh"
if [[ -x "${ROOT}/.venv-voice/bin/python" ]]; then
  PY="${ROOT}/.venv-voice/bin/python"
else
  PY="${PYTHON:-python3}"
fi
export PYTHONUNBUFFERED=1
EXTRA=()
need_device=1
for a in "$@"; do
  if [[ "${a}" == "--device" ]]; then
    need_device=0
  fi
done
if [[ "${need_device}" -eq 1 && -n "${GO2_VOICE_DEVICE:-}" ]]; then
  EXTRA+=(--device "${GO2_VOICE_DEVICE}")
fi
exec "${PY}" "${ROOT}/scripts/listen_voice.py" "$@" "${EXTRA[@]}"
