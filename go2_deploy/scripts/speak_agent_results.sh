#!/usr/bin/env bash
# 监听 agent 回执 /tmp/go2_agent_result.jsonl，把状态译成中文并播报。
# 独立进程，不改控制环。默认只读文件末尾之后的新行。
# 未编译的旧二进制没有 speak 字段时，由本脚本按 skill/status 自己生成中文。
# Usage:
#   bash scripts/speak_agent_results.sh
#   bash scripts/speak_agent_results.sh --from-start
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${ROOT}/.venv-piper"
RESULT="${GO2_AGENT_RESULT_FILE:-/tmp/go2_agent_result.jsonl}"
FROM_START=0
if [[ "${1:-}" == "--from-start" ]]; then
  FROM_START=1
fi

if [[ ! -x "${VENV}/bin/python" ]]; then
  echo "Piper 环境不存在，先运行: bash scripts/setup_piper.sh" >&2
  exit 1
fi

bash "${ROOT}/scripts/piper_server.sh" start

echo "[speak] watching ${RESULT}"
echo "[speak] Ctrl+C 结束播报（不影响机器狗控制）"

export GO2_AGENT_RESULT_FILE="${RESULT}"
export GO2_SPEAK_FROM_START="${FROM_START}"
export GO2_SAY_SH="${ROOT}/scripts/say.sh"
exec "${VENV}/bin/python" - "${ROOT}" << 'PY'
import json
import os
import subprocess
import sys
import time

root = sys.argv[1]
say_sh = os.environ.get("GO2_SAY_SH", os.path.join(root, "scripts", "say.sh"))
path = os.environ.get("GO2_AGENT_RESULT_FILE", "/tmp/go2_agent_result.jsonl")
from_start = os.environ.get("GO2_SPEAK_FROM_START", "0") == "1"

SKILL_ZH = {
    "walk": "走路",
    "trot": "小跑",
    "wtw": "行走",
    "ts": "扭腰",
    "simple_rl": "基础行走",
    "walk_jump": "跳走",
    "run_250": "奔跑",
    "turn": "转圈",
    "backflip": "后空翻",
    "spring_jump": "弹簧跳",
    "hop": "连续小跳",
    "idle": "",
    "(none)": "",
}


def phrase(obj: dict):
    status = str(obj.get("status") or "")
    # 台词只由 Flash/快路径在发令时说一句。正弦等会 emit 很多段，
    # 每段 running/succeeded 都不要再播，否则会连说「小跑完成」。
    if status in ("running", "succeeded"):
        return None
    speak = str(obj.get("speak") or "").strip()
    if speak:
        return speak
    skill = str(obj.get("skill") or "")
    name = SKILL_ZH.get(skill, skill)
    if status in ("ok",) or skill == "idle":
        return "已就绪，等待指令"
    if status == "failed":
        return f"{name}失败" if name else "动作失败"
    if status == "rejected":
        return "无法执行该动作"
    return None


def speak_text(text: str) -> None:
    print(f"[speak] {text}", flush=True)
    cmd = ["bash", say_sh, text]
    if os.environ.get("GO2_SPEAK_NO_PLAY") == "1":
        cmd.insert(2, "--no-play")
    subprocess.run(cmd, check=False)


offset = 0
if not from_start and os.path.exists(path):
    offset = os.path.getsize(path)

print(f"[speak] offset={offset} from_start={from_start}", flush=True)
while True:
    try:
        if not os.path.exists(path):
            time.sleep(0.2)
            continue
        size = os.path.getsize(path)
        if size < offset:
            offset = 0
        if size == offset:
            time.sleep(0.15)
            continue
        with open(path, "r", encoding="utf-8") as f:
            f.seek(offset)
            while True:
                line = f.readline()
                if not line:
                    break
                offset = f.tell()
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = phrase(obj)
                if text:
                    speak_text(text)
    except KeyboardInterrupt:
        print("\n[speak] stopped", flush=True)
        break
PY
