#!/usr/bin/env bash
# Start MuJoCo sim + go2_deploy controller (Sim2Sim).
# Usage:
#   bash run_sim.sh              # default: wtw
#   bash run_sim.sh wtw
#   bash run_sim.sh ts
#   bash run_sim.sh simple_rl
#   bash run_sim.sh nav
#   bash run_sim.sh handstand
#   bash run_sim.sh legstand
#   bash run_sim.sh legstand_timed
#   bash run_sim.sh handstand_timed
#   bash run_sim.sh turn
#   bash run_sim.sh backflip
#   bash run_sim.sh backflip_double
#   bash run_sim.sh trot
#   bash run_sim.sh walk_jump
#   bash run_sim.sh spring_jump
#   bash run_sim.sh run
#   bash run_sim.sh run_250
#   bash run_sim.sh hop
#   bash run_sim.sh agent
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
CTRL="${1:-wtw}"
SIM_BIN="${HOME}/unitree_mujoco/simulate/build/unitree_mujoco"
CTRL_BIN="${ROOT}/build/go2_deploy"
# Must use MuJoCo 3.2.7 (unitree_mujoco incompatible with system 3.12)
export LD_LIBRARY_PATH="${HOME}/local/mujoco-3.2.7/lib:${LD_LIBRARY_PATH:-}"

SIM_ARGS=()
case "${CTRL}" in
  wtw|ts|simple_rl|handstand|legstand|legstand_timed|handstand_timed)
    SCENE="${ROOT}/scenes/scene_flat.xml"
    if [[ ! -f "${SCENE}" ]]; then
      echo "Missing flat scene: ${SCENE}"
      exit 1
    fi
    SIM_ARGS+=(-s "${SCENE}")
    ;;
  turn|backflip|backflip_double|trot|walk_jump|run|run_250|hop)
    SCENE="${ROOT}/scenes/scene_flat.xml"
    if [[ ! -f "${SCENE}" ]]; then
      echo "Missing flat scene: ${SCENE}"
      exit 1
    fi
    SIM_ARGS+=(-s "${SCENE}")
    ;;
  agent)
    # Agent + vision: empty field + lidar for approach (not the corridor)
    SCENE="${ROOT}/scenes/scene_nav.xml"
    if [[ ! -f "${SCENE}" ]]; then
      SCENE="${ROOT}/scenes/scene_flat.xml"
    fi
    SIM_ARGS+=(-s "${SCENE}" -l 1)
    ;;
  spring_jump)
    SCENE="${ROOT}/scenes/scene_spring_jump.xml"
    if [[ ! -f "${SCENE}" ]]; then
      echo "Missing spring_jump scene: ${SCENE}"
      exit 1
    fi
    SIM_ARGS+=(-s "${SCENE}")
    ;;
  nav)
    # Standalone nav sim: corridor walls + NE opening + pillars
    SCENE="${ROOT}/scenes/scene_nav_corridor.xml"
    if [[ ! -f "${SCENE}" ]]; then
      echo "Missing nav corridor scene: ${SCENE}"
      exit 1
    fi
    SIM_ARGS+=(-s "${SCENE}" -l 1)
    ;;
  jump|jump_high)
    echo "Refused: ${CTRL} is disabled. Use hop (in-place bounce) or walk_jump (directional)."
    exit 1
    ;;
  *)
    echo "Unknown controller: ${CTRL}"
    echo "Use: wtw | ts | simple_rl | nav | handstand | legstand | legstand_timed | handstand_timed | turn | backflip | backflip_double | trot | walk_jump | spring_jump | run | run_250 | hop | agent"
    exit 1
    ;;
esac

if [[ ! -x "${SIM_BIN}" ]]; then
  echo "Missing sim binary: ${SIM_BIN}"
  exit 1
fi
if [[ ! -x "${CTRL_BIN}" ]]; then
  echo "Missing controller: ${CTRL_BIN}"
  exit 1
fi

cleanup() {
  if [[ -n "${SIM_PID:-}" ]] && kill -0 "${SIM_PID}" 2>/dev/null; then
    kill "${SIM_PID}" 2>/dev/null || true
  fi
  if [[ "${AUDIO_STARTED:-0}" -eq 1 ]]; then
    bash "${ROOT}/scripts/stop_audio.sh" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

echo "==> start unitree_mujoco (MuJoCo 3.2.7)"
cd "$(dirname "${SIM_BIN}")"
"${SIM_BIN}" "${SIM_ARGS[@]}" &
SIM_PID=$!
sleep 2

echo "==> start go2_deploy ${CTRL} (loopback, NOT real robot)"
echo "    Keyboard (focus MuJoCo): Enter=START  Q+Z=Sit  Q+X=Stand  Q+C=Ctrl  Q+V=Stop  WASD/JL=cmd"
if [[ "${CTRL}" == "nav" ]]; then
  echo "    Nav corridor: 四周墙 + 东北开口 + 柱子；lidar 开"
  echo "    Nav: Ctrl 后自动终点=朝向往前 2.5m；G 循环预设；B 开始/停止"
fi
if [[ "${CTRL}" == "handstand" ]]; then
  echo "    After Ctrl: ~1.5s warmup then rise and hold; A (no Q) to recover"
fi
if [[ "${CTRL}" == "legstand" ]]; then
  echo "    After Ctrl: skill starts after ~1.5s warmup; WASD/JL = small cmd (gym hold only)"
fi
if [[ "${CTRL}" == "legstand_timed" ]]; then
  echo "    Timed front-leg stand. After Ctrl: ~1.5s warmup, rise ~6s, hold 10s, then policy recover."
  echo "    duration/hold is yaml hold_s (default 10). A (no Q) forces recover early. Old 'legstand' unchanged."
fi
if [[ "${CTRL}" == "handstand_timed" ]]; then
  echo "    Timed rear-leg handstand (v4). After Ctrl: ~1.5s warmup, rise ~6s, hold 10s, then policy recover."
  echo "    duration/hold is yaml hold_s (default 10). A (no Q) forces recover early. Old 'handstand' unchanged."
fi
if [[ "${CTRL}" == "turn" ]]; then
  echo "    Flat floor. After Ctrl: auto circle vx=0.3 wz=0.6. Deploy kd=2.5 + action rate limit. WASD/JL override; Q+V stop"
fi
if [[ "${CTRL}" == "backflip" ]]; then
  echo "    Flat floor. After Ctrl: single backflip ~2s then hold. Replay: A (no Q)"
fi
if [[ "${CTRL}" == "backflip_double" ]]; then
  echo "    Flat floor. After Ctrl: double backflip ~3s then hold. Replay: A (no Q)"
fi
if [[ "${CTRL}" == "trot" ]]; then
  echo "    Flat floor. After Ctrl: ~0.5s hold then trot. WASD/JL = vx/vy/wz"
fi
if [[ "${CTRL}" == "walk_jump" ]]; then
  echo "    Flat floor. After Ctrl: ~0.5s hold then bouncing gait. WASD/JL = vx/vy/wz"
fi
if [[ "${CTRL}" == "spring_jump" ]]; then
  echo "    scene_spring_jump.xml (knee ±25). After Ctrl: ~0.5s hold, jump flag at ~1.1s. Manual jump: A after warmup (no Q)"
fi
if [[ "${CTRL}" == "run" ]]; then
  echo "    scene_hackathon.xml. After Ctrl: stand. Hold W -> warm-start then run ~2.0 m/s; release W to stand"
fi
if [[ "${CTRL}" == "run_250" ]]; then
  echo "    Flat floor. After Ctrl: stand. Hold W -> run (model_250). Release W: policy decel then stand. Old 'run' unchanged."
fi
if [[ "${CTRL}" == "hop" ]]; then
  echo "    Flat floor. After Ctrl: continuous small hops (~8s). Replay: A (no Q)."
fi
if [[ "${CTRL}" == "agent" ]]; then
  echo "    Agent multi-skill (empty field + lidar for vision)."
  echo "    视图相机自动跟随 base_link；Esc 切回自由相机，Enter 重新跟随。"
  echo "    Send JSON (see 使用说明.md):"
  echo "      bash scripts/send_agent_cmd.sh '{\"skill\":\"run_250\",\"duration_s\":1.0,\"vx\":1.2}'"
  echo "    Vision find-and-go:"
  echo "      source .venv_vision/bin/activate && python vision/find_and_go.py --target chair --camera sim"
  echo "    RGB: /tmp/go2_cam_rgb.jpg   lidar bridge: /tmp/go2_lidar_bridge.json"
  echo "    E-stop: Q+V soft damp. Switch: official Stand kp=60 bridge."
  echo "    语音 agent（听写+发令，一个终端）:"
  echo "      bash scripts/start_voice_agent.sh sim"
  echo "    播报 USB 耳机: 下面自动 start_audio.sh"
  bash "${ROOT}/scripts/start_audio.sh"
  AUDIO_STARTED=1
fi
echo "    (USB: set joystick_type to xbox|switch|yahboom|betop in unitree_mujoco/simulate/config.yaml)"
cd "$(dirname "${CTRL_BIN}")"
"${CTRL_BIN}" "${CTRL}"
