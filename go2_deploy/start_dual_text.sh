#!/usr/bin/env bash
# 仿真 + 真机双开（文本命令版，不用语音）。
# 自动拉起狗载 agent + Point-LIO SLAM + MuJoCo。
# 启动后另开终端用 bash scripts/start_voice_agent.sh text --remote '...' 发命令。
# 安全闸：倒立 / 后空翻 只在仿真执行，不会发到真机。
#
# 用法:
#   bash start_dual_text.sh
#   GO2_DUAL_SKIP_SLAM=1 bash start_dual_text.sh
#
# 发命令（另开终端）:
#   bash scripts/start_voice_agent.sh text --remote '导航往前走四米'
#   bash scripts/start_voice_agent.sh text --dry-run '走出正弦足迹'
#
# 收尾: 回到本终端按 Enter 退出（自动停仿真 + 真机 agent + SLAM）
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
  echo "[dual-text] 收尾中..."
  if [[ -n "${SIM_PID}" ]] && kill -0 "${SIM_PID}" 2>/dev/null; then
    kill "${SIM_PID}" 2>/dev/null || true
    sleep 1
  fi
  pkill -x unitree_mujoco 2>/dev/null || true
  pkill -x go2_deploy 2>/dev/null || true
  bash "${ROOT}/scripts/stop_audio.sh" >/dev/null 2>&1 || true
  if [[ "${SLAM_STARTED}" == "1" ]]; then
    bash "${HELPER}" slam-stop >/dev/null 2>&1 || true
  fi
  if [[ "${REAL_STARTED}" == "1" ]]; then
    bash "${HELPER}" stop >/dev/null 2>&1 || true
  fi
  echo "[dual-text] 已收尾（仿真 + 真机 agent + SLAM）"
}
trap cleanup EXIT INT TERM

if [[ ! -x "${HELPER}" ]]; then
  echo "找不到 ${HELPER}" >&2
  exit 1
fi

echo "=============================="
echo "  仿真 + 真机 双开（文本命令版）"
echo "  （含 Point-LIO SLAM）"
echo "=============================="
echo ""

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
    echo "[dual-text] WARN: SLAM 启动失败，继续双开；nav 将回退 sport/local" >&2
  fi
fi
echo ""

echo "==> [3/4] 启动 MuJoCo 仿真（后台窗口）"
echo "    仿真窗口会弹出，键盘操作: Enter=START  Q+Z=Sit  Q+X=Stand  Q+C=Ctrl"
bash "${ROOT}/run_sim.sh" agent &
SIM_PID=$!
sleep 3
echo ""

echo "==> [4/4] 请在两侧都进入 Ctrl 模式："
echo ""
echo "    真机手柄:"
echo "      START → L1+R1 (Sit) → L1+R2 (Stand) → L1+A (Ctrl)"
echo "    仿真窗口（点击窗口使其获得焦点）:"
echo "      Enter (START) → Q+Z (Sit) → Q+X (Stand) → Q+C (Ctrl)"
echo ""
echo "    急停: 真机 L1+Y / 仿真 Q+V"
echo "    真机导航日志应出现 pose=slam"
echo ""
SENTINEL="/tmp/dual_text_ready"
rm -f "${SENTINEL}"
if [[ -t 0 ]]; then
  read -r -p "两侧都到 Ctrl 后按 Enter... "
else
  echo "    （后台运行：两侧到 Ctrl 后执行 touch ${SENTINEL}）"
  while [[ ! -f "${SENTINEL}" ]]; do sleep 1; done
  rm -f "${SENTINEL}"
fi
echo ""

echo "================================================"
echo "  现在可以发命令了（另开一个终端）："
echo ""
echo "  cd ${ROOT}"
echo "  bash scripts/start_voice_agent.sh text --remote '导航往前走四米'"
echo "  bash scripts/start_voice_agent.sh text --remote '往前走一米'"
echo "  bash scripts/start_voice_agent.sh text --dry-run '走出正弦足迹'  # 只演练"
echo ""
echo "  看狗执行结果: bash ${HELPER} tail"
echo "  看 SLAM/agent: bash ${HELPER} status"
echo "  急停: 真机 L1+Y / 仿真 Q+V"
echo "  安全闸: 倒立 / 后空翻 只在仿真执行，不会发到真机"
echo ""
echo "  收尾: 回到本终端按 Enter 退出"
echo "================================================"
echo ""

if [[ -t 0 ]]; then
  read -r -p "按 Enter 退出（自动收尾仿真 + 真机 agent + SLAM）..."
else
  echo "（后台运行：退出时执行 touch /tmp/dual_text_exit）"
  SENTINEL="/tmp/dual_text_exit"
  rm -f "${SENTINEL}"
  while [[ ! -f "${SENTINEL}" ]]; do sleep 1; done
  rm -f "${SENTINEL}"
fi
echo "[dual-text] 退出中..."
