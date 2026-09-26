#!/usr/bin/env bash
# 在本快照目录创建独立 Piper TTS 环境。
# 不碰 conda、系统 site-packages、也不碰已有的 .venv-voice（FunASR 听写）。
# Usage:
#   bash scripts/setup_piper.sh
# 环境变量：
#   PIPER_PYTHON  优先系统 Python；若缺少 venv 模块则用 miniconda 解释器
#                 只作为 venv 的基座，包仍装进本目录 .venv-piper
#   PIPER_VOICE   默认 zh_CN-huayan-medium
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${ROOT}/.venv-piper"
VOICE_DIR="${ROOT}/voices"
VOICE="${PIPER_VOICE:-zh_CN-huayan-medium}"
PY="${PIPER_PYTHON:-}"

pick_python() {
  local cand
  for cand in "${PY}" /usr/bin/python3 "${HOME}/miniconda3/bin/python" /home/dell/miniconda3/bin/python; do
    [[ -n "${cand}" && -x "${cand}" ]] || continue
    if [[ "${cand}" == *"/envs/"* ]]; then
      echo "跳过已有 conda 环境解释器: ${cand}" >&2
      continue
    fi
    if "${cand}" -c 'import venv,ensurepip' >/dev/null 2>&1; then
      PY="${cand}"
      return 0
    fi
  done
  return 1
}

if ! pick_python; then
  echo "找不到带 venv 的 Python。系统 python3.10 缺 python3-venv；也未找到 miniconda 基座。" >&2
  exit 1
fi
if [[ "${VENV}" == *".venv-voice"* ]]; then
  echo "拒绝写入听写环境 .venv-voice" >&2
  exit 1
fi
if [[ "${PY}" == *"/envs/"* ]]; then
  echo "拒绝在已有 conda 环境里装包: ${PY}" >&2
  exit 1
fi

echo "==> Python: ${PY} ($("${PY}" --version))"
echo "==> venv:   ${VENV}"
echo "==> voice:  ${VOICE} -> ${VOICE_DIR}"
echo "==> 包只进入 .venv-piper，不写入 conda base / Genesis / .venv-voice"

if [[ -d "${VENV}" && ! -x "${VENV}/bin/python" ]]; then
  echo "==> 清理上次失败的空 venv"
  rm -rf "${VENV}"
fi

"${PY}" -m venv "${VENV}"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

python -m pip install -U pip
python -m pip install "piper-tts[zh,http]"

mkdir -p "${VOICE_DIR}"
echo "==> 下载音色 ${VOICE}"
download_voice_mirror() {
  local name="$1"
  local lang_path="$2"
  local mirror="${PIPER_HF_MIRROR:-https://hf-mirror.com}"
  local base="${mirror}/rhasspy/piper-voices/resolve/v1.0.0/${lang_path}"
  echo "官方 downloader 失败，改从 ${mirror} 拉取 ${name}" >&2
  curl -L --fail --retry 3 --connect-timeout 20 -o "${VOICE_DIR}/${name}.onnx.json" "${base}/${name}.onnx.json"
  curl -L --fail --retry 3 --connect-timeout 20 -o "${VOICE_DIR}/${name}.onnx" "${base}/${name}.onnx"
}

if [[ ! -f "${VOICE_DIR}/${VOICE}.onnx" ]]; then
  if ! python -m piper.download_voices "${VOICE}" --data-dir "${VOICE_DIR}"; then
    download_voice_mirror zh_CN-huayan-medium "zh/zh_CN/huayan/medium"
    VOICE="zh_CN-huayan-medium"
  fi
fi
if [[ ! -f "${VOICE_DIR}/${VOICE}.onnx" ]]; then
  echo "音色下载失败" >&2
  exit 1
fi

WAV="${VOICE_DIR}/piper_install_test.wav"
echo "==> 合成试听文件 ${WAV}"
python -m piper -m "${VOICE}" --data-dir "${VOICE_DIR}" -f "${WAV}" -- "你好，语音播报模块已安装。"

echo
echo "安装完成。"
echo "  独立环境: ${VENV}"
echo "  未改动: conda、.venv-voice、go2_deploy 旧目录"
echo "  试听: bash scripts/say.sh '你好，我是机器狗。'"
echo "  服务: bash scripts/piper_server.sh start"
echo "  回执播报: bash scripts/speak_agent_results.sh"
echo "  音色: ${VOICE}"
echo "  试听 wav: ${WAV}"
echo
echo "注意：现在不要启动播报。先用现有二进制验证「引入音频之前」的行为。"
