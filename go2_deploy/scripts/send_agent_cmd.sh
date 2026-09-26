#!/usr/bin/env bash
# 向 agent 发送一条 JSON 技能指令（演示 / Cursor 封装终端用）。
#
# Usage:
#   bash scripts/send_agent_cmd.sh '{"skill":"run_250","duration_s":1.0,"vx":1.2}'
#   bash scripts/send_agent_cmd.sh '{"skill":"walk","dx":1.0,"vx":0.4}'
#   bash scripts/send_agent_cmd.sh '{"skill":"wtw","nod":true,"nod_count":2}'
#   bash scripts/send_agent_cmd.sh '{"skill":"wtw","pitch":0.3,"duration_s":2.0}'
#   bash scripts/send_agent_cmd.sh '{"mode":"sequence","steps":[{"skill":"walk","dx":1.0},{"skill":"hop"}]}'
#
# 环境变量 GO2_AGENT_CMD_FILE 可改命令文件路径（默认 /tmp/go2_agent_cmd.jsonl）
# 真机：GO2_AGENT_REMOTE=1 时经 go2_agent_cmd.sh 长连接追加到狗
# 倒立 / 后空翻仍写入本地（仿真可跑），真机发送由 go2_agent_cmd.sh 安全闸拦截
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
FILE="${GO2_AGENT_CMD_FILE:-/tmp/go2_agent_cmd.jsonl}"
if [[ $# -eq 0 ]]; then
  echo "usage: $0 '<json-or-skill-name>'" >&2
  echo "example: $0 '{\"skill\":\"run_250\",\"duration_s\":1.0,\"vx\":1.2}'" >&2
  exit 1
fi
LINE="$*"
# 若传入的是裸技能名，包成 JSON，便于终端演示
if [[ "${LINE}" != \{* ]]; then
  LINE="{\"skill\":\"${LINE}\"}"
fi
echo "${LINE}" >> "${FILE}"
REMOTE="${GO2_AGENT_REMOTE:-}"
HELPER="${GO2_AGENT_CMD_SH:-$(cd "${ROOT}/.." && pwd)/go2_agent_cmd.sh}"
if [[ "${REMOTE}" == "1" || "${REMOTE}" == "true" || "${REMOTE}" == "yes" || "${REMOTE}" == "on" ]]; then
  if [[ -f "${HELPER}" ]]; then
    bash "${HELPER}" send "${LINE}"
  else
    echo "WARN: GO2_AGENT_REMOTE=1 但找不到 ${HELPER}" >&2
  fi
else
  echo "OK → ${FILE}"
  echo "    ${LINE}"
fi
