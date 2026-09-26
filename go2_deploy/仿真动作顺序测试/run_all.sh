#!/usr/bin/env bash
# 仿真：按顺序执行全部演示动作。
#
# 终端 A（先开仿真，MuJoCo 焦点开机到 Ctrl）：
#   cd /home/dell/genesis/go2_deploy
#   bash run_sim.sh agent
#   Enter → Q+Z Sit → Q+X Stand → Q+C Ctrl
#
# 终端 B（狗站稳、出现 idle/ready 后再跑）：
#   cd /home/dell/genesis/go2_deploy
#   bash 仿真动作顺序测试/run_all.sh
#
# 可选：
#   bash 仿真动作顺序测试/run_all.sh --wait      # 等上一条回执再发下一条
#   bash 仿真动作顺序测试/run_all.sh --print     # 只打印命令，不发
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SEND="${ROOT}/scripts/send_agent_cmd.sh"
RESULT="${GO2_AGENT_RESULT_FILE:-/tmp/go2_agent_result.jsonl}"
MODE="queue"
if [[ "${1:-}" == "--wait" ]]; then
  MODE="wait"
elif [[ "${1:-}" == "--print" ]]; then
  MODE="print"
fi

# 顺序：直行3米，后退，左移，右移，绕圈，原地自转一圈，右转90度，左转180度，
#       往前跳，原地跳，立定跳远，点头，抬头，低头，奔跑，扭屁股，走正弦。
STEPS=(
  '{"id":"seq_01_forward3","skill":"trot","dx":3.0,"vx":0.4}'
  '{"id":"seq_02_back","skill":"trot","dx":1.0,"vx":-0.4}'
  '{"id":"seq_03_left","skill":"trot","vy":0.35,"duration_s":2.5}'
  '{"id":"seq_04_right","skill":"trot","vy":-0.35,"duration_s":2.5}'
  '{"id":"seq_05_circle","skill":"wtw","vx":0.35,"wz":0.6,"yaw_deg":360}'
  '{"id":"seq_06_spin360","skill":"wtw","wz":0.85,"yaw_deg":360}'
  '{"id":"seq_07_right90","skill":"wtw","wz":-0.85,"yaw_deg":-90}'
  '{"id":"seq_08_left180","skill":"wtw","wz":0.85,"yaw_deg":180}'
  '{"id":"seq_09_jump_fwd","skill":"walk_jump","vx":0.4,"duration_s":2.0}'
  '{"id":"seq_10_hop","skill":"hop","duration_s":3.0}'
  '{"id":"seq_11_spring","skill":"spring_jump"}'
  '{"id":"seq_12_nod","skill":"wtw","nod":true,"nod_count":2}'
  '{"id":"seq_13_look_up","skill":"wtw","pitch":-0.3,"duration_s":2.0}'
  '{"id":"seq_14_look_down","skill":"wtw","pitch":0.3,"duration_s":2.0}'
  '{"id":"seq_15_run","skill":"run_250","duration_s":2.0,"vx":1.2}'
  '{"id":"seq_16a_twist","skill":"ts","vx":0,"wz":0.6,"duration_s":0.4}'
  '{"id":"seq_16b_twist","skill":"ts","vx":0,"wz":-0.6,"duration_s":0.8}'
  '{"id":"seq_16c_twist","skill":"ts","vx":0,"wz":0.6,"duration_s":0.8}'
  '{"id":"seq_16d_twist","skill":"ts","vx":0,"wz":-0.6,"duration_s":0.8}'
  '{"id":"seq_16e_twist","skill":"ts","vx":0,"wz":0.6,"duration_s":0.4}'
)

# 正弦足迹：vx 保持正，vy = A * sin(...)
SIN_N=16
for i in $(seq 0 $((SIN_N - 1))); do
  vy="$(python3 -c "import math; print(round(0.22*math.sin(2*math.pi*${i}/8), 4))")"
  STEPS+=("{\"id\":\"seq_17_sine_$(printf '%02d' "$i")\",\"skill\":\"trot\",\"vx\":0.35,\"vy\":${vy},\"duration_s\":0.4}")
done

wait_cmd() {
  local id="$1"
  local timeout_s="${2:-90}"
  local i=0
  local max=$((timeout_s * 2))
  while (( i < max )); do
    if [[ -f "${RESULT}" ]]; then
      local line
      line="$(grep -F "\"id\":\"${id}\"" "${RESULT}" 2>/dev/null | tail -1 || true)"
      if [[ "${line}" == *'"status":"succeeded"'* ]]; then
        echo "    OK  ${id}"
        return 0
      fi
      if [[ "${line}" == *'"status":"failed"'* || "${line}" == *'"status":"rejected"'* ]]; then
        echo "    FAIL ${id}  ${line}"
        return 1
      fi
    fi
    sleep 0.5
    i=$((i + 1))
  done
  echo "    TIMEOUT ${id}"
  return 1
}

echo "共 ${#STEPS[@]} 步  mode=${MODE}"
echo "工作目录: ${ROOT}"

if [[ "${MODE}" == "print" ]]; then
  for step in "${STEPS[@]}"; do
    echo "bash scripts/send_agent_cmd.sh '${step}'"
  done
  exit 0
fi

if [[ "${MODE}" == "queue" ]]; then
  joined="$(printf '%s,' "${STEPS[@]}")"
  joined="${joined%,}"
  payload="{\"mode\":\"sequence\",\"steps\":[${joined}]}"
  echo "一次入队全部步骤，由 agent 按顺序执行"
  bash "${SEND}" "${payload}"
  echo
  echo "看进度："
  echo "  tail -f /tmp/go2_agent_result.jsonl"
  echo "急停：MuJoCo 窗口 Q+V"
  exit 0
fi

for step in "${STEPS[@]}"; do
  id="$(python3 -c "import json,sys; print(json.loads(sys.argv[1]).get('id',''))" "${step}")"
  echo "==> ${id}"
  echo "    ${step}"
  bash "${SEND}" "${step}"
  wait_cmd "${id}" 90 || true
done

echo "全部发令结束"
