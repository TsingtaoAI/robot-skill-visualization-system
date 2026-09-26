#!/usr/bin/env python3
"""用 go2_deploy 的语音环境跑听写和发令。stdin/stdout 都是一行一个 JSON。

本进程必须用 deploy/.venv-voice 的 Python 启动。播报只生成 wav，不走 USB 耳机。
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

DEPLOY = Path(__file__).resolve().parents[2] / "go2_deploy"
SCRIPTS = DEPLOY / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

os.chdir(DEPLOY)


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _load_env() -> None:
    for name in (".env", ".env.local"):
        path = DEPLOY / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _synthesize(text: str) -> bytes:
    text = (text or "").strip()
    if not text:
        return b""
    fd, name = tempfile.mkstemp(prefix="go2_browser_", suffix=".wav")
    os.close(fd)
    out = Path(name)
    env = os.environ.copy()
    env["PIPER_OUT"] = str(out)
    try:
        subprocess.run(
            ["bash", str(SCRIPTS / "say.sh"), "--no-play", text],
            cwd=str(DEPLOY),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if out.is_file() and out.stat().st_size > 44:
            return out.read_bytes()
    finally:
        try:
            out.unlink()
        except OSError:
            pass
    return b""


def main() -> int:
    _load_env()
    os.environ["GO2_AGENT_REMOTE"] = "0"
    import deepseek_brain as brain_mod
    import listen_voice as lv

    brain_mod.emit = _log
    lv.emit = _log
    brain = brain_mod.Brain(camera="sim", dry_run=False, allow_llm=True, on_log=_log)

    def speak_to_browser(text: str) -> None:
        text = (text or "").strip()
        if not text:
            brain._browser_wav = b""
            return
        brain._browser_speak = text
        brain._browser_wav = _synthesize(text)
        _log(f"BRAIN_SPEAK {text}")

    brain.speak_async = speak_to_browser  # type: ignore[method-assign]
    brain.warmup()
    engine = lv.AsrEngine(
        model=os.environ.get("FUNASR_MODEL", "iic/SenseVoiceSmall"),
        device=lv.pick_asr_device("auto"),
        language="zh",
        hotword=lv.DEFAULT_HOTWORDS,
    )
    print(json.dumps({"ready": True}, ensure_ascii=False), flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            pcm = base64.b64decode(msg.get("pcm") or "")
            text = engine.transcribe(pcm) if pcm else ""
            brain._browser_wav = b""
            brain._browser_speak = ""
            plan = brain.handle(text) if text else None
            speak = str((plan or {}).get("speak") or getattr(brain, "_browser_speak", "") or "")
            wav = getattr(brain, "_browser_wav", b"") or b""
            print(
                json.dumps(
                    {
                        "text": text,
                        "speak": speak,
                        "plan": plan,
                        "wav_b64": base64.b64encode(wav).decode("ascii") if wav else "",
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        except Exception as exc:
            _log(f"WORKER_ERR {exc}")
            print(json.dumps({"error": str(exc)}, ensure_ascii=False), flush=True)
    brain.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
