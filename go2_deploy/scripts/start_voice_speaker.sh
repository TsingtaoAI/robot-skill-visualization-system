#!/usr/bin/env bash
# 使用 Jetson 上的 Lenovo MCP01 音响进行免耳机语音交互
# 采集链路: SSH 到 Jetson → MCP01 麦克风 arecord → 管道 → PC 的 voice_agent.py
# 播放链路: PC 的 Piper TTS 合成 WAV → SSH 到 Jetson → MCP01 喇叭 aplay
#
# 用法:
#   bash scripts/start_voice_speaker.sh              启动语音代理（对着音响说话即可）
#   bash scripts/start_voice_speaker.sh --vad-only   只测麦克风/VAD，不加载 ASR
#   bash scripts/start_voice_speaker.sh --once       转写一句后退出
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# source 环境变量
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

# Python 虚拟环境
if [[ -x "${ROOT}/.venv-voice/bin/python" ]]; then
  PY="${ROOT}/.venv-voice/bin/python"
else
  PY="${PYTHON:-python3}"
fi
export PYTHONUNBUFFERED=1

# Jetson 地址（WiFi）
JETSON_HOST="${GO2_JETSON_HOST:-192.168.1.101}"
JETSON_USER="${GO2_JETSON_USER:-unitree}"

# 检查 Jetson 在线
if ! ping -c 1 -W 2 "${JETSON_HOST}" >/dev/null 2>&1; then
  echo "[speaker] 错误：Jetson ${JETSON_HOST} 不可达" >&2
  exit 1
fi

# 设置 TTS 播放走 Jetson MCP01（say.sh 的 play_robot 模式）
export GO2_PLAY_BACKEND="robot"
export GO2_JETSON_HOST="${JETSON_HOST}"
export GO2_JETSON_USER="${JETSON_USER}"
GENESIS="$(cd "${ROOT}/.." && pwd)"
export GO2_AGENT_CMD_SH="${GO2_AGENT_CMD_SH:-${GENESIS}/go2_agent_cmd.sh}"

# 设置 MCP01 播放音量到 80%（防止重启后恢复默认低音量）
ssh -o BatchMode=yes -o ConnectTimeout=3 -o StrictHostKeyChecking=no \
  "${JETSON_USER}@${JETSON_HOST}" \
  "amixer -c MCP01 set PCM 100% >/dev/null 2>&1; amixer -c MCP01 cset numid=5 100% >/dev/null 2>&1; amixer -c MCP01 cset numid=7 120 >/dev/null 2>&1" \
  2>/dev/null || true

echo "[speaker] Jetson=${JETSON_HOST}  采集=MCP01→SSH管道  播放=Piper→SSH→MCP01"

# 启动 Piper TTS HTTP 服务
bash "${ROOT}/scripts/piper_server.sh" start 2>/dev/null || true

# 启动回执播报（旁路，不进控制环）
PID_FILE="${ROOT}/voices/speak_agent.pid"
if [[ ! -f "${PID_FILE}" ]] || ! kill -0 "$(cat "${PID_FILE}" 2>/dev/null)" 2>/dev/null; then
  mkdir -p "${ROOT}/voices"
  nohup bash "${ROOT}/scripts/speak_agent_results.sh" \
    >"${ROOT}/voices/speak_agent.log" 2>&1 &
  echo $! > "${PID_FILE}"
  echo "[speaker] 回执播报已启动 pid=$(cat "${PID_FILE}")"
else
  echo "[speaker] 回执播报已在运行 pid=$(cat "${PID_FILE}")"
fi

# 启动命令转发（SSH 长连接到狗）
if [[ -x "${GO2_AGENT_CMD_SH}" ]]; then
  bash "${GO2_AGENT_CMD_SH}" mux-start 2>/dev/null || true
  export GO2_AGENT_REMOTE=1
  echo "[speaker] 命令转发已启动"
fi

echo "[speaker] === 开始语音交互（对着音响说话即可）==="
echo "[speaker] Ctrl+C 停止"

# SSH 管道采集 + voice_agent：Jetson MCP01 arecord → stdin → voice_agent.py
# 找物会另开 SSH 拉相机，必须 -n / DEVNULL，否则会把这条 PCM 管道读空。
# MCP01 只支持 48kHz 采集，PC 端 resample 到 16kHz 给 ASR。
# pipefail 关掉：子进程 BrokenPipe 不应把整个 speaker 循环打死。
set +e
while true; do
  ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=no \
    -o ServerAliveInterval=3 -o ServerAliveCountMax=3 \
    "${JETSON_USER}@${JETSON_HOST}" \
    "arecord -D plughw:MCP01,0 -f S16_LE -r 48000 -c 1 -t raw -q" \
    | "${PY}" "${ROOT}/scripts/resample_pipe.py" \
    | "${PY}" "${ROOT}/scripts/voice_agent.py" real --source=stdin "$@"
  echo "[speaker] 语音管道断开，2秒后重连..." >&2
  sleep 2
done
