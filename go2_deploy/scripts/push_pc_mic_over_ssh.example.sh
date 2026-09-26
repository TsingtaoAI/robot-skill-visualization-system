#!/usr/bin/env bash
# 在「有麦克风的那台电脑」上跑（SSH 客户端 / 笔记本），把 PCM 推到计算电脑上的 FunASR。
# 计算电脑上的 MuJoCo 仿真听不到这台机器的麦，必须这样灌，或把 USB 麦插在计算电脑上。
#
# 用法（在有麦的电脑上）:
#   bash push_pc_mic_over_ssh.example.sh dell@计算电脑
set -euo pipefail
HOST="${1:?usage: $0 user@compute-host}"
REMOTE_ROOT="${2:-/home/dell/genesis/go2_deploy_准备安装眼睛}"
DEVICE="${GO2_VOICE_DEVICE:-default}"
echo "本机 arecord → ssh ${HOST} → listen_voice.py --source stdin"
arecord -D "${DEVICE}" -f S16_LE -r 16000 -c 1 -t raw -q \
  | ssh -C "${HOST}" "cd '${REMOTE_ROOT}' && PYTHONUNBUFFERED=1 bash scripts/listen_voice.sh --source stdin"
