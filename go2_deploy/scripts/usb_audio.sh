#!/usr/bin/env bash
# 选出 USB 声卡的采集/播放设备。可 source，也可直接执行看结果。
# 环境变量（已设置则不覆盖）：
#   GO2_VOICE_DEVICE   ALSA 采集，如 plughw:3,0
#   GO2_PLAY_DEVICE    ALSA 播放，如 plughw:3,0
#   GO2_PULSE_SOURCE   Pulse 采集名
#   GO2_PULSE_SINK     Pulse 播放名
set -euo pipefail

usb_pick_alsa() {
  local kind="$1" # capture | playback
  local cmd=arecord
  [[ "${kind}" == "playback" ]] && cmd=aplay
  local line card dev
  line="$("${cmd}" -l 2>/dev/null | grep -iE 'USB|PnP|Headset|Dongle|C-Media|Jabra|Logitech' | grep -i '^card' | head -n 1 || true)"
  if [[ -z "${line}" ]]; then
    return 1
  fi
  card="$(echo "${line}" | sed -n 's/^card \([0-9][0-9]*\):.*/\1/p')"
  dev="$(echo "${line}" | sed -n 's/.*device \([0-9][0-9]*\):.*/\1/p')"
  [[ -n "${card}" && -n "${dev}" ]] || return 1
  echo "plughw:${card},${dev}"
}

usb_pick_pulse() {
  local kind="$1" # source | sink
  local cmd="pactl list short ${kind}s"
  ${cmd} 2>/dev/null | grep -iE 'usb|PnP|Headset' | grep -vi monitor | awk '{print $2}' | head -n 1 || true
}

GO2_VOICE_DEVICE="${GO2_VOICE_DEVICE:-}"
GO2_PLAY_DEVICE="${GO2_PLAY_DEVICE:-}"
GO2_PULSE_SOURCE="${GO2_PULSE_SOURCE:-}"
GO2_PULSE_SINK="${GO2_PULSE_SINK:-}"

if [[ -z "${GO2_VOICE_DEVICE}" ]]; then
  GO2_VOICE_DEVICE="$(usb_pick_alsa capture || true)"
fi
if [[ -z "${GO2_PLAY_DEVICE}" ]]; then
  GO2_PLAY_DEVICE="$(usb_pick_alsa playback || true)"
fi
if [[ -z "${GO2_PULSE_SOURCE}" ]]; then
  GO2_PULSE_SOURCE="$(usb_pick_pulse source || true)"
fi
if [[ -z "${GO2_PULSE_SINK}" ]]; then
  GO2_PULSE_SINK="$(usb_pick_pulse sink || true)"
fi

export GO2_VOICE_DEVICE GO2_PLAY_DEVICE GO2_PULSE_SOURCE GO2_PULSE_SINK

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "GO2_VOICE_DEVICE=${GO2_VOICE_DEVICE:-"(none)"}"
  echo "GO2_PLAY_DEVICE=${GO2_PLAY_DEVICE:-"(none)"}"
  echo "GO2_PULSE_SOURCE=${GO2_PULSE_SOURCE:-"(none)"}"
  echo "GO2_PULSE_SINK=${GO2_PULSE_SINK:-"(none)"}"
  if [[ -z "${GO2_VOICE_DEVICE}" ]]; then
    echo "没有识别到 USB 麦克风。arecord -l：" >&2
    arecord -l >&2 || true
    exit 1
  fi
fi
