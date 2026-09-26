#!/usr/bin/env bash
# 仿真 + 真机双开入口（按《使用说明_20260918》网络/音频链路）：
#   本脚本拉起 MuJoCo 仿真、狗载 agent、Point-LIO SLAM；语音 agent 需另开终端。
#
# 流程（本脚本只跑 ①–④，然后占位等待；语音必须另开一个终端启动）:
#   ① 狗载 agent + SSH 长连接（go2_agent_cmd.sh start）
#   ② 狗上 Point-LIO + 位姿桥（/tmp/go2_slam_pose.json）
#   ③ MuJoCo 仿真窗口 + 仿真 controller（run_sim.sh agent）
#   ④ 等待两侧进入 Ctrl，然后打印「另开终端」的语音命令行并占位
#   ⑤ 【另开终端】语音 agent（real）：同一条指令 ① 写本机 /tmp/go2_agent_cmd.jsonl
#      给仿真执行 ② 经 SSH 长连接转发狗上给真机执行；
#      安全闸：倒立 / 后空翻 只在仿真执行，绝不 SSH 到真机。
#
# 音频路由（0918 版）:
#   音箱：固定用机器狗上的 MCP01（GO2_PLAY_BACKEND=robot，Piper→SSH→aplay）。
#   麦克风：优先电脑上的 USB 麦（arecord 检测 USB/PnP 声卡，直采 16kHz）；
#           电脑没有 USB 麦时，回退狗上 MCP01（SSH arecord 48k→重采样）。
#           可用 GO2_DUAL_MIC=pc|robot|auto 强制选择（默认 auto=自动检测）。
#   收尾：先在语音终端 Ctrl+C，再回本终端按 Enter；本脚本 cleanup 也会兜底
#         杀掉另开终端残留的 voice_agent / speaker / resample 进程。
#
# 用法:
#   bash start_dual.sh
#   GO2_DUAL_SKIP_SLAM=1 bash start_dual.sh     # 跳过狗上 SLAM
#   GO2_DUAL_MIC=pc bash start_dual.sh          # 强制电脑 USB 麦
#   GO2_DUAL_MIC=robot bash start_dual.sh       # 强制狗上 MCP01 麦
#
# 前提（0918 拓扑）:
#   1. 路由器通电；电脑 enp2s0 插路由器 LAN，IP 192.168.1.100/24
#   2. 狗通电等约 1 分钟，wlan0 自动上线 192.168.1.101（ping 得通）
#   3. enp0s31f6 校园网线不要拔（FunASR/DeepSeek 走它出公网，狗端不联网）
#   4. MCP01 插在狗拓展坞上（音箱 + 麦克风回退）
#   5. 电脑插了 USB 麦就优先用电脑麦；不插则自动用狗上 MCP01
#   6. .env 里有 DEEPSEEK_API_KEY
set -euo pipefail

# 自动设置 DISPLAY（Trae/SSH 终端可能没有）
if [[ -z "${DISPLAY:-}" ]] && [[ -S /tmp/.X11-unix/X0 ]]; then
  export DISPLAY=:0
fi

ROOT="$(cd "$(dirname "$0")" && pwd)"
GENESIS="$(cd "${ROOT}/.." && pwd)"
HELPER="${GENESIS}/go2_agent_cmd.sh"
SKIP_SLAM="${GO2_DUAL_SKIP_SLAM:-0}"

SIM_PID=""
REAL_STARTED=0
SLAM_STARTED=0
CLEANING=0

cleanup() {
  [[ "${CLEANING}" == "1" ]] && return 0
  CLEANING=1
  echo ""
  echo "[dual] 收尾中..."
  if [[ -n "${SIM_PID}" ]] && kill -0 "${SIM_PID}" 2>/dev/null; then
    kill "${SIM_PID}" 2>/dev/null || true
    sleep 1
  fi
  pkill -x unitree_mujoco 2>/dev/null || true
  pkill -x go2_deploy 2>/dev/null || true    # PC 上的仿真 controller
  # 另开终端启动的语音链路（兜底，正常应先在语音终端 Ctrl+C）
  pkill -f "scripts/voice_agent.py" 2>/dev/null || true
  pkill -f "scripts/start_voice_speaker.sh" 2>/dev/null || true
  pkill -f "scripts/resample_pipe.py" 2>/dev/null || true   # 狗麦回退链路的本地重采样
  bash "${ROOT}/scripts/stop_audio.sh" >/dev/null 2>&1 || true
  if [[ "${SLAM_STARTED}" == "1" ]]; then
    bash "${HELPER}" slam-stop >/dev/null 2>&1 || true
  fi
  if [[ "${REAL_STARTED}" == "1" ]]; then
    bash "${HELPER}" stop >/dev/null 2>&1 || true
  fi
  echo "[dual] 已收尾（仿真 + 真机 agent + SLAM + 音频）"
}
trap cleanup EXIT INT TERM

if [[ ! -x "${HELPER}" ]]; then
  echo "找不到 ${HELPER}，请确认在 genesis 根目录下运行" >&2
  exit 1
fi

# ---- 网络与音频路由（0918：PC/狗都在路由器 192.168.1.x 网段）----
if [[ -z "${GO2_JETSON_HOST:-}" ]]; then
  if ping -c 1 -W 1 192.168.1.101 >/dev/null 2>&1; then
    GO2_JETSON_HOST=192.168.1.101
  elif ping -c 1 -W 1 192.168.123.18 >/dev/null 2>&1; then
    GO2_JETSON_HOST=192.168.123.18
  else
    GO2_JETSON_HOST=192.168.1.101
  fi
fi
export GO2_JETSON_HOST
export GO2_JETSON_USER="${GO2_JETSON_USER:-unitree}"
# 音箱固定走狗上 MCP01：本脚本所有子进程（仿真回执播报 / 语音 TTS）都继承
export GO2_PLAY_BACKEND="robot"

echo "=============================="
echo "  仿真 + 真机 双开模式"
echo "  （含 Point-LIO SLAM）"
echo "  Jetson : ${GO2_JETSON_USER}@${GO2_JETSON_HOST}"
echo "  音箱   : 机器狗 MCP01（固定）"
echo "  麦克风 : 自动（电脑 USB 麦优先，无则回退狗上 MCP01）"
echo "  安全   : 倒立 / 后空翻 不发真机"
echo "=============================="
echo ""

# ---- 预检：狗必须在线 ----
if ! ping -c 2 -W 2 "${GO2_JETSON_HOST}" >/dev/null 2>&1; then
  echo "[dual] ping ${GO2_JETSON_HOST} 不通。" >&2
  echo "       检查：路由器通电 / 电脑 enp2s0=192.168.1.100 插 LAN / 狗通电约 1 分钟（wlan0 自动上线）" >&2
  echo "       极端情况见使用说明第 3 章 WiFi 修复（有线直连 192.168.123.18 跑 go2_wifi_fix.sh）" >&2
  exit 1
fi

echo "==> [1/4] 启动狗载 agent + SSH 长连接"
bash "${HELPER}" start
REAL_STARTED=1
bash "${HELPER}" status
echo ""

if [[ "${SKIP_SLAM}" == "1" ]]; then
  echo "==> [2/4] 跳过 SLAM（GO2_DUAL_SKIP_SLAM=1）"
else
  echo "==> [2/4] 启动狗上 Point-LIO + 位姿桥"
  if bash "${HELPER}" slam-start; then
    SLAM_STARTED=1
  else
    echo "[dual] WARN: SLAM 启动失败，继续双开；nav 将回退 sport/local" >&2
  fi
fi
echo ""

# ---- 提前选好麦克风，决定第 5 步给用户的命令行 ----
# shellcheck disable=SC1091
source "${ROOT}/scripts/usb_audio.sh"
MIC_MODE="${GO2_DUAL_MIC:-auto}"
case "${MIC_MODE}" in
  auto)
    if [[ -n "${GO2_VOICE_DEVICE:-}" ]]; then
      MIC_MODE="pc"
    else
      MIC_MODE="robot"
    fi
    ;;
  pc|robot) ;;
  *)
    echo "[dual] GO2_DUAL_MIC 只能是 auto | pc | robot（当前=${GO2_DUAL_MIC}）" >&2
    exit 1
    ;;
esac
if [[ "${MIC_MODE}" == "pc" && -z "${GO2_VOICE_DEVICE:-}" ]]; then
  echo "[dual] GO2_DUAL_MIC=pc 但 arecord 没检测到电脑 USB 麦；改用 GO2_DUAL_MIC=auto|robot" >&2
  exit 1
fi

# 另开终端要用的语音命令行（音箱固定狗 MCP01，显式带上 host/backend）
if [[ "${MIC_MODE}" == "pc" ]]; then
  VOICE_CMD="cd '${ROOT}' && GO2_PLAY_BACKEND=robot GO2_JETSON_HOST=${GO2_JETSON_HOST} bash scripts/start_voice_agent.sh real"
  MIC_DESC="电脑 USB 麦（${GO2_VOICE_DEVICE}，arecord 直采 16kHz）"
else
  VOICE_CMD="cd '${ROOT}' && GO2_JETSON_HOST=${GO2_JETSON_HOST} bash scripts/start_voice_speaker.sh"
  MIC_DESC="狗上 MCP01（电脑未检测到 USB 麦；SSH arecord 48k→重采样）"
fi

# MCP01 播放音量兜底
ssh -o BatchMode=yes -o ConnectTimeout=3 -o StrictHostKeyChecking=no \
  "${GO2_JETSON_USER}@${GO2_JETSON_HOST}" \
  "amixer -c MCP01 set PCM 100% >/dev/null 2>&1; amixer -c MCP01 cset numid=5 100% >/dev/null 2>&1; amixer -c MCP01 cset numid=7 120 >/dev/null 2>&1" \
  2>/dev/null || true

echo "==> [3/4] 启动 MuJoCo 仿真（本终端后台窗口）"
echo "    仿真窗口会弹出，键盘操作: Enter=START  Q+Z=Sit  Q+X=Stand  Q+C=Ctrl"
echo "    （仿真侧回执/TTS 也会经 SSH 播报到狗 MCP01）"
bash "${ROOT}/run_sim.sh" agent &
SIM_PID=$!
sleep 3
echo ""

echo "==> [4/4] 请在两侧都进入 Ctrl 模式："
echo ""
echo "    真机手柄:"
echo "      START → L1+Y（如红灯先复位）→ L1+R1 (Sit) → L1+R2 (Stand) → L1+A (Ctrl)"
echo "    仿真窗口（点击窗口使其获得焦点）:"
echo "      Enter (START) → Q+Z (Sit) → Q+X (Stand) → Q+C (Ctrl)"
echo ""
echo "    急停: 真机 L1+Y / 仿真 Q+V"
echo "    真机导航日志应出现 pose=slam"
echo ""

echo "================================================"
echo "  两侧都到 Ctrl 后，【另开一个终端】启动语音 agent："
echo ""
echo "  麦克风 = ${MIC_DESC}"
echo "  音箱   = 狗 MCP01（Piper → SSH → aplay）"
echo ""
echo "  ${VOICE_CMD}"
echo ""
echo "  启动标志: BRAIN_READY ... remote=on"
echo "            PC 麦 capture=arecord:... / 狗麦 VOICE_READY source=stdin"
echo "  安全闸  : 倒立 / 后空翻只在仿真执行，不会 SSH 到真机"
echo "================================================"
echo ""

SENTINEL="/tmp/dual_ready"
rm -f "${SENTINEL}"
if [[ -t 0 ]]; then
  read -r -p "两侧都到 Ctrl、语音命令已在新终端跑起来后，回本终端按 Enter（仅占位，暂不退出）... "
else
  echo "    （后台运行：语音起来后执行 touch ${SENTINEL}）"
  while [[ ! -f "${SENTINEL}" ]]; do sleep 1; done
  rm -f "${SENTINEL}"
fi
echo ""

echo "================================================"
echo "  双开进行中：仿真 + 真机 agent + SLAM + 语音（另一个终端）"
echo ""
echo "  看狗执行结果: bash ${HELPER} tail"
echo "  看 SLAM/agent: bash ${HELPER} status"
echo "  急停        : 真机 L1+Y / 仿真 Q+V"
echo ""
echo "  收尾顺序:"
echo "    1) 先去语音终端按 Ctrl+C"
echo "    2) 回本终端按 Enter（自动停仿真 + 真机 agent + SLAM + 音频）"
echo "================================================"
echo ""

EXIT_SENTINEL="/tmp/dual_exit"
rm -f "${EXIT_SENTINEL}"
if [[ -t 0 ]]; then
  read -r -p "按 Enter 退出并自动收尾... "
else
  echo "（后台运行：退出时执行 touch ${EXIT_SENTINEL}）"
  while [[ ! -f "${EXIT_SENTINEL}" ]]; do sleep 1; done
  rm -f "${EXIT_SENTINEL}"
fi
echo "[dual] 退出中..."
