#!/usr/bin/env bash
# 安装仿真听写依赖（FunASR + 本机已有的 torch）。
# 模型在首次 listen_voice.py 时从 ModelScope 下载 SenseVoiceSmall。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FUNASR="${FUNASR_ROOT:-/home/dell/genesis/FunASR}"
PY="${PYTHON:-python3}"
VENV="${ROOT}/.venv-voice"

echo "==> voice venv: ${VENV}"
if [[ ! -d "${VENV}" ]]; then
  "${PY}" -m venv --system-site-packages "${VENV}"
fi
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
python -m pip install -U pip wheel
if [[ -d "${FUNASR}" ]]; then
  echo "==> pip install -e ${FUNASR}"
  python -m pip install -e "${FUNASR}"
else
  echo "==> pip install funasr (PyPI)"
  python -m pip install funasr
fi
python -m pip install sounddevice soundfile numpy kaldi-native-fbank
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "gpus", torch.cuda.device_count())
import funasr
print("funasr", getattr(funasr, "__version__", "ok"))
PY
echo
echo "下一步:"
echo "  bash ${ROOT}/scripts/listen_voice.sh --list-devices"
echo "  bash ${ROOT}/scripts/listen_voice.sh --source pc"
echo "真机导入后改 --source go2（尚未实现），必须用机器狗自身麦克风。"
