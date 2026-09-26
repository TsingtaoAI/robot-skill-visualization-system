#!/usr/bin/env python3
"""FunASR 转写 → DeepSeek-V4.1-Flash → 直接写 agent JSON。

不经过 Cursor，不另开终端。Flash 强制关闭 thinking，JSON 短输出。
停下 / 打招呼走本地快路径；其余口令一律打模型。
"""
from __future__ import annotations

import http.client
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
_GENESIS = ROOT.parent
if str(_GENESIS) not in sys.path:
    sys.path.insert(0, str(_GENESIS))
try:
    from go2_cmd_safety import filter_payload_for_real
except ImportError:  # pragma: no cover - helper lives next to go2_agent_cmd.sh
    filter_payload_for_real = None  # type: ignore[assignment]
DEFAULT_CMD_FILE = "/tmp/go2_agent_cmd.jsonl"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_BASE = "https://api.deepseek.com"
PROMPT_FILE = ROOT / "prompts" / "go2_flash_system.txt"

ALLOWED_SKILLS = {
    "trot",
    "walk",
    "wtw",
    "walk_jump",
    "run_250",
    "spring_jump",
    "hop",
    "nav",
    "ts",
    "legstand_timed",
    "handstand_timed",
}
FORBIDDEN_SKILLS = {
    "run",
    "jump",
    "jump_high",
    "simple_rl",
    "backflip",
    "backflip_double",
    "handstand",
    "legstand",
    "turn",
}
DEFAULT_WALK_SKILL = "trot"
SPIN_WZ = 0.6
SPIN_WZ_FAST = 0.85  # in-place timed/closed-loop rotate stick magnitude
CIRCLE_VX = 0.35
CIRCLE_WZ = 0.6
YAW_DEG_TURN_FALLBACK = 30.0  # legacy "turn": duration_s → yaw_deg conversion rate
CN_UNIT = {"十": 10.0, "百": 100.0, "千": 1000.0, "万": 10000.0}
TWIST_WAIST_STEPS = [
    {"skill": "ts", "vx": 0.0, "wz": 0.6, "duration_s": 0.4},
    {"skill": "ts", "vx": 0.0, "wz": -0.6, "duration_s": 0.8},
    {"skill": "ts", "vx": 0.0, "wz": 0.6, "duration_s": 0.8},
    {"skill": "ts", "vx": 0.0, "wz": -0.6, "duration_s": 0.8},
    {"skill": "ts", "vx": 0.0, "wz": 0.6, "duration_s": 0.4},
]
FIND_ZH = {
    "椅子": "chair",
    "凳子": "chair",
    "桌子": "table",
    "桌": "table",
    "人": "person",
    "行人": "person",
    "瓶子": "bottle",
    "杯子": "cup",
    "箱子": "box",
    "盒子": "box",
    "门": "door",
    "沙发": "sofa",
    "床": "bed",
    "电脑": "laptop",
    "笔记本": "laptop",
    "包": "backpack",
    "书包": "backpack",
}
CN_NUM = {
    "半": 0.5,
    "零": 0.0,
    "一": 1.0,
    "二": 2.0,
    "两": 2.0,
    "俩": 2.0,
    "三": 3.0,
    "四": 4.0,
    "五": 5.0,
    "六": 6.0,
    "七": 7.0,
    "八": 8.0,
    "九": 9.0,
    "十": 10.0,
}
NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")
DIR_JUMP_RE = re.compile(r"(往前|向前|往后|向后|往左|向左|往右|向右)跳")
LEFT_TURN_RE = re.compile(r"左转|向左转|往左转")
RIGHT_TURN_RE = re.compile(r"右转|向右转|往右转")
FLASH_CODE_RUNNER = ROOT / "scripts" / "run_flash_code.py"
MAX_CODE_STEPS = 40
CODE_TIMEOUT_S = 2.5


def emit(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = val


def load_api_key() -> str:
    load_dotenv(ROOT / ".env")
    load_dotenv(ROOT / ".env.local")
    key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if key:
        return key
    cfg = Path.home() / ".config" / "deepseek" / "api_key"
    if cfg.is_file():
        return cfg.read_text(encoding="utf-8").strip()
    return ""


def load_system_prompt() -> str:
    if PROMPT_FILE.is_file():
        return PROMPT_FILE.read_text(encoding="utf-8").strip()
    return "只输出 JSON：{\"action\":\"skill\",\"skill\":\"trot\",\"dx\":1,\"vx\":0.4}"


def compact(text: str) -> str:
    return re.sub(r"\s+", "", text or "").strip("。．.，,！!？?；;：:、")


def first_number(text: str, default: float | None = None) -> float | None:
    m = NUM_RE.search(text)
    if m:
        return float(m.group(1))
    for i, ch in enumerate(text):
        if ch in CN_NUM:
            val = CN_NUM[ch]
            if ch == "十" and i + 1 < len(text) and text[i + 1] in CN_NUM:
                val = 10.0 + CN_NUM[text[i + 1]]
            return val
    return default


def seconds_or_meters(text: str) -> tuple[float | None, float | None]:
    sec = None
    dx = None
    m = re.search(r"(\d+(?:\.\d+)?|[半一二两俩三四五六七八九十]+)秒", text)
    if m:
        sec = first_number(m.group(1), 1.0)
    m = re.search(r"(\d+(?:\.\d+)?|[半一二两俩三四五六七八九十]+)米", text)
    if m:
        dx = first_number(m.group(1), 1.0)
    return sec, dx


def plan_skill(skill: str, **kwargs: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"action": "skill", "skill": skill}
    out.update({k: v for k, v in kwargs.items() if v is not None})
    return out


def spin_wz(text: str) -> float:
    return -SPIN_WZ if "右" in text else SPIN_WZ


def cn_to_number(text: str) -> float | None:
    """中文数字，支持十/百，如 四十五=45、九十=90、一百八十=180。"""
    total = 0.0
    cur = 0.0
    found = False
    for ch in text:
        if ch in CN_UNIT:
            found = True
            unit = CN_UNIT[ch]
            if unit >= 10000.0:
                total = (total + (cur or 1.0)) * unit
                cur = 0.0
            elif unit >= 100.0:
                total += (cur or 1.0) * unit
                cur = 0.0
            else:
                cur = (cur or 1.0) * unit
        elif ch in CN_NUM:
            found = True
            cur += CN_NUM[ch]
    return total + cur if found else None


def circle_count(text: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?|[半一二两俩三四五六七八九十百千]+)\s*圈", text)
    if not m:
        return 1.0
    token = m.group(1)
    if token == "半":
        return 0.5
    if re.fullmatch(r"\d+(?:\.\d+)?", token):
        return float(token)
    return cn_to_number(token) or 1.0


def rotation_angle_deg(text: str) -> float | None:
    """解析转向角度：'90度'、'九十度'、'转180'。返回度数或 None。"""
    m = re.search(r"(\d+(?:\.\d+)?|[半一二两俩三四五六七八九十百千零]+)\s*度", text)
    if m:
        token = m.group(1)
        if token == "半":
            return 0.5
        if re.fullmatch(r"\d+(?:\.\d+)?", token):
            return float(token)
        return cn_to_number(token)
    m = re.search(r"转(?:个|到)?\s*(\d{1,4}(?:\.\d+)?)", text)
    if m:
        return float(m.group(1))
    return None


def rotation_sign(text: str) -> float:
    """左/逆时针为正，右/顺时针为负（与 C++ wz、yaw_deg 约定一致）。"""
    if re.search(r"顺时针|向右|往右|朝右|右转", text):
        return -1.0
    return 1.0


def yaw_spin_plan(text: str, yaw_deg: float, vx: float = 0.0) -> dict[str, Any]:
    """wtw 自转/绕圈：yaw_deg 闭环停转（IMU），duration_s 仅作安全超时。"""
    sign = rotation_sign(text)
    deg = max(1.0, min(1080.0, abs(yaw_deg))) * sign
    # 绕圈前进时偏航角速度更慢，给更宽超时
    rate = 15.0 if vx else 20.0
    timeout = max(4.0, min(30.0, abs(deg) / rate + 5.0))
    wz = (CIRCLE_WZ if vx else SPIN_WZ_FAST) * sign
    return plan_skill("wtw", vx=(vx or None), wz=wz, yaw_deg=deg, duration_s=timeout)


def in_place_spin_plan(text: str, duration: float | None) -> dict[str, Any]:
    return plan_skill("wtw", wz=spin_wz(text) * (SPIN_WZ_FAST / SPIN_WZ),
                      duration_s=duration or 2.0)


def twist_waist_plan() -> dict[str, Any]:
    return {
        "action": "sequence",
        "speak": "好，扭腰",
        "steps": [dict(step) for step in TWIST_WAIST_STEPS],
    }


def fast_path(text: str) -> dict[str, Any] | None:
    """处理停下、打招呼和找物口令；其余动作交给 DeepSeek。"""
    t = compact(text)
    if not t:
        return {"action": "ignore"}
    if re.fullmatch(r"(你好|您好|在吗|喂+|哈喽|hello)", t, re.I):
        return {"action": "ignore"}
    if re.search(r"停下|停止|取消|别找|不要找", t):
        return {"action": "stop"}
    # 找物快路径：寻找X / 去找X / 找一找X / 找X / 寻X —— 不走 LLM
    m = re.search(r"(?:去)?(?:寻找|找一找|找|寻)(.+)", t)
    if m:
        raw = re.sub(r"^(?:一个|一只|一张|一把|一条|一台|一)", "", m.group(1)).strip()
        if raw:
            target = FIND_ZH.get(raw, raw)
            return {"action": "find", "target": target}
    return None


def extract_json_object(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no json object")
    return json.loads(text[start : end + 1])


def sanitize_skill_payload(obj: dict[str, Any]) -> dict[str, Any] | None:
    skill = str(obj.get("skill") or "").strip()
    remapped_turn = skill == "turn"
    if remapped_turn:
        skill = "wtw"
    if skill in FORBIDDEN_SKILLS:
        if skill == "run":
            skill = "run_250"
        else:
            return None
    if skill not in ALLOWED_SKILLS:
        return None
    out: dict[str, Any] = {"skill": skill}
    for key in (
        "vx",
        "vy",
        "wz",
        "dx",
        "dy",
        "gx",
        "gy",
        "goal_x",
        "goal_y",
        "duration_s",
        "pitch",
        "yaw_deg",
        "nod_count",
        "nod_period_s",
    ):
        if key in obj and obj[key] is not None:
            try:
                out[key] = float(obj[key])
            except (TypeError, ValueError):
                pass
    if "goal_x" in out and "gx" not in out:
        out["gx"] = out.pop("goal_x")
    else:
        out.pop("goal_x", None)
    if "goal_y" in out and "gy" not in out:
        out["gy"] = out.pop("goal_y")
    else:
        out.pop("goal_y", None)
    if obj.get("nod") is True:
        out["nod"] = True
        out["nod_count"] = int(out.get("nod_count") or 2)
    if "pitch" in out:
        out["pitch"] = max(-0.3, min(0.3, float(out["pitch"])))
    if "yaw_deg" in out:
        out["yaw_deg"] = max(-1080.0, min(1080.0, float(out["yaw_deg"])))
    if skill == "run_250" and "vx" not in out:
        out["vx"] = 1.2
    if remapped_turn:
        # Legacy turn skill → wtw closed-loop yaw spin (turn only twisted the
        # body and barely moved the legs). duration_s≈deg/30 mapping.
        out.pop("vx", None)
        wz_sign = -1.0 if float(out.get("wz") or 0.0) < 0 else 1.0
        if "yaw_deg" not in out:
            dur = float(out.pop("duration_s", 6.0) or 6.0)
            out["yaw_deg"] = wz_sign * max(-1080.0, min(1080.0, dur * YAW_DEG_TURN_FALLBACK))
        else:
            out.pop("duration_s", None)
        if "wz" not in out:
            out["wz"] = wz_sign * SPIN_WZ_FAST
    if skill == "spring_jump":
        out = {"skill": skill}
    if skill == "hop":
        out = {
            "skill": "hop",
            "duration_s": max(0.2, min(20.0, float(out.get("duration_s") or 3.0))),
        }
    if skill == "legstand_timed":
        hold = float(out.get("duration_s") or 10.0)
        out = {
            "skill": "legstand_timed",
            "duration_s": max(4.0, min(12.0, hold)),
        }
    if skill == "handstand_timed":
        hold = float(out.get("duration_s") or 10.0)
        out = {
            "skill": "handstand_timed",
            "duration_s": max(4.0, min(12.0, hold)),
        }
    if skill == "nav":
        if "gx" not in out and "dx" not in out:
            out["dx"] = 2.5
        if "dx" in out:
            out["dx"] = max(0.2, min(8.0, float(out["dx"])))
        if "dy" in out:
            out["dy"] = max(-4.0, min(4.0, float(out["dy"])))
        if "gx" in out:
            out["gx"] = max(-20.0, min(20.0, float(out["gx"])))
        if "gy" in out:
            out["gy"] = max(-20.0, min(20.0, float(out["gy"])))
        if "vx" in out:
            out["vx"] = max(0.2, min(1.0, float(out["vx"])))
        if "duration_s" in out:
            out["duration_s"] = max(1.0, min(60.0, float(out["duration_s"])))
        return out
    if "duration_s" in out:
        out["duration_s"] = max(0.2, min(30.0, float(out["duration_s"])))
    if "dx" in out:
        try:
            raw_dx = float(out["dx"])
        except (TypeError, ValueError):
            out.pop("dx", None)
        else:
            # dx is always a positive distance. LLM sometimes sends dx=-1 for
            # backward; that used to clamp to 0 and skip closed-loop reverse.
            if raw_dx < 0.0:
                vx = 0.0
                if out.get("vx") is not None:
                    try:
                        vx = float(out["vx"])
                    except (TypeError, ValueError):
                        vx = 0.0
                if vx >= -1.0e-6:
                    back = 1.2 if skill == "run_250" else 0.4
                    out["vx"] = -abs(vx) if abs(vx) > 1.0e-6 else -back
            dist = min(8.0, abs(raw_dx))
            if dist < 0.05:
                out.pop("dx", None)
            else:
                out["dx"] = dist
    return out


def sanitize_speak(obj: dict[str, Any] | None) -> str:
    if not obj:
        return ""
    text = re.sub(r"\s+", " ", str(obj.get("speak") or "")).strip()
    text = text.strip("\"'`")
    if len(text) > 24:
        text = text[:24]
    return text


def default_speak(plan: dict[str, Any]) -> str:
    action = str(plan.get("action") or "")
    if action == "ignore":
        return ""
    if action == "stop":
        return "好，停下"
    if action == "find":
        return "好，去找"
    if action in ("sequence", "code"):
        steps = plan.get("steps") or []
        if steps and all(str(s.get("skill") or "") == "ts" for s in steps):
            return "好，扭腰"
        return "好，开始做"
    skill = str(plan.get("skill") or "")
    if skill == "ts":
        return "好，扭腰"
    if skill == "hop":
        return "好，蹦一下"
    if skill == "legstand_timed":
        return "好，倒立"
    if skill == "handstand_timed":
        return "好，后腿倒立"
    if skill == "spring_jump":
        return "好，跳一下"
    if skill == "run_250":
        return "好，跑起来"
    if skill == "nav":
        return "好，开始导航"
    if skill == "walk_jump":
        return "好，跳着走"
    if skill == "wtw":
        if plan.get("nod"):
            return "好，点头"
        if plan.get("yaw_deg") is not None:
            try:
                deg = float(plan["yaw_deg"])
                if abs(abs(deg) - 360.0) < 1.0:
                    return "好，转一圈"
                return "好，转身"
            except (TypeError, ValueError):
                return "好，转身"
        pitch = plan.get("pitch")
        if pitch is not None:
            try:
                # wtw 策略实测：正 pitch 低头，负 pitch 抬头
                if float(pitch) > 0:
                    return "好，低头"
                if float(pitch) < 0:
                    return "好，抬头"
            except (TypeError, ValueError):
                pass
        return "好"
    if skill in ("trot", "walk"):
        try:
            wz = float(plan["wz"]) if plan.get("wz") is not None else 0.0
            vx = float(plan["vx"]) if plan.get("vx") is not None else 0.0
            if wz:
                if abs(vx) > 0.05:
                    return "好，绕圈"
                return "好，转身"
            if plan.get("vy"):
                return "好，横着走"
            if vx < 0:
                return "好，往后走"
        except (TypeError, ValueError):
            pass
        return "好，往前走"
    return "好"


def attach_speak(plan: dict[str, Any], raw: dict[str, Any] | None = None) -> dict[str, Any]:
    speak = sanitize_speak(raw) or sanitize_speak(plan) or default_speak(plan)
    if speak:
        plan["speak"] = speak
    else:
        plan.pop("speak", None)
    return plan


def normalize_code(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, list):
        lines = [str(x).rstrip("\n") for x in raw]
        text = "\n".join(lines)
    else:
        text = str(raw)
    text = text.replace("\r\n", "\n").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:python)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def clamp_code_step(step: dict[str, Any]) -> dict[str, Any]:
    out = dict(step)
    if "vx" in out:
        out["vx"] = max(-1.2, min(1.2, float(out["vx"])))
    if "vy" in out:
        out["vy"] = max(-0.5, min(0.5, float(out["vy"])))
    if "wz" in out:
        out["wz"] = max(-1.0, min(1.0, float(out["wz"])))
    if "duration_s" in out:
        out["duration_s"] = max(0.3, min(2.0, float(out["duration_s"])))
    return out


def sanitize_plan(obj: dict[str, Any]) -> dict[str, Any] | None:
    action = str(obj.get("action") or "").strip()
    if not action and obj.get("skill"):
        action = "skill"
    if not action and obj.get("steps"):
        action = "sequence"
    if not action and obj.get("target"):
        action = "find"
    if action == "ignore":
        return {"action": "ignore"}
    if action == "stop":
        return {"action": "stop"}
    if action == "find":
        target = str(obj.get("target") or "").strip().lower()
        if not target:
            return None
        target = re.sub(r"[^a-z0-9_]+", "", target)
        return {"action": "find", "target": target or "chair"}
    if action == "code":
        code = normalize_code(obj.get("code"))
        if not code:
            return None
        return {"action": "code", "code": code}
    if action == "sequence":
        steps = []
        for item in obj.get("steps") or []:
            if isinstance(item, dict):
                one = sanitize_skill_payload(item)
                if one:
                    steps.append(one)
        if not steps:
            return None
        return {"action": "sequence", "steps": steps}
    if action == "skill":
        one = sanitize_skill_payload(obj)
        if not one:
            return None
        return {"action": "skill", **one}
    return None


class DeepSeekClient:
    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE,
        timeout_s: float = 12.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        parsed = urlparse(base_url if "://" in base_url else "https://" + base_url)
        self.host = parsed.hostname or "api.deepseek.com"
        self.port = parsed.port
        self.timeout_s = timeout_s
        self.system = load_system_prompt()
        self._conn: http.client.HTTPSConnection | None = None
        self._ssl = ssl.create_default_context()
        self._path = "/v1/chat/completions"
        self._headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Connection": "keep-alive",
        }

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def connect(self) -> None:
        conn = self._connection()
        if conn.sock is None:
            conn.connect()
        if conn.sock is not None:
            try:
                conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

    def warmup(self) -> float:
        """预热 TLS + 服务端 prompt cache。不发狗指令。"""
        t0 = time.perf_counter()
        self.connect()
        self.complete("点头")
        return (time.perf_counter() - t0) * 1000.0

    def _connection(self) -> http.client.HTTPSConnection:
        if self._conn is None:
            self._conn = http.client.HTTPSConnection(
                self.host,
                self.port,
                timeout=self.timeout_s,
                context=self._ssl,
            )
        return self._conn

    def complete(self, user_text: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system},
                {"role": "user", "content": user_text},
            ],
            "temperature": 0,
            "max_tokens": 900,
            "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled"},
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                self.connect()
                conn = self._connection()
                conn.request("POST", self._path, body=body, headers=self._headers)
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status >= 400:
                    raise RuntimeError(f"http {resp.status}: {raw[:300]!r}")
                data = json.loads(raw.decode("utf-8"))
                content = data["choices"][0]["message"]["content"]
                return extract_json_object(content)
            except Exception as e:
                last_err = e
                self.close()
                if attempt == 0:
                    continue
        raise RuntimeError(f"deepseek failed: {last_err}")


class Brain:
    def __init__(
        self,
        camera: str = "sim",
        iface: str = "",
        cmd_file: str = DEFAULT_CMD_FILE,
        dry_run: bool = False,
        allow_llm: bool = True,
        on_log: Callable[[str], None] = emit,
    ) -> None:
        self.camera = camera
        if not iface and camera == "real":
            try:
                if str(ROOT) not in sys.path:
                    sys.path.insert(0, str(ROOT))
                from vision.dog_net import local_dog_iface

                iface = local_dog_iface()
            except Exception:
                iface = ""
        self.iface = iface
        self.cmd_file = Path(os.environ.get("GO2_AGENT_CMD_FILE", cmd_file))
        self.dry_run = dry_run
        self.allow_llm = allow_llm
        self.log = on_log
        self.remote = os.environ.get("GO2_AGENT_REMOTE", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self._agent_cmd_sh = Path(
            os.environ.get("GO2_AGENT_CMD_SH", str(ROOT.parent / "go2_agent_cmd.sh"))
        )
        self.client: DeepSeekClient | None = None
        self._find_proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._cmd_fp = None
        self._speak_th: threading.Thread | None = None
        if allow_llm:
            key = load_api_key()
            if key:
                self.client = DeepSeekClient(
                    key,
                    model=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL),
                    base_url=os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE),
                    timeout_s=float(os.environ.get("DEEPSEEK_TIMEOUT_S", "12")),
                )
            else:
                self.log("BRAIN_WARN 未找到 DEEPSEEK_API_KEY，仅快路径可用")

    def warmup(self) -> None:
        if self.client is None:
            return
        try:
            ms = self.client.warmup()
            self.log(f"BRAIN_WARM ms={ms:.0f}")
        except Exception as e:
            self.log(f"BRAIN_WARM_ERR {e}")

    def close(self) -> None:
        if self.client:
            self.client.close()
        if self._cmd_fp is not None:
            try:
                self._cmd_fp.close()
            except Exception:
                pass
            self._cmd_fp = None
        self.stop_find()
        th = self._speak_th
        if th is not None and th.is_alive():
            th.join(timeout=8.0)

    def handle(self, text: str) -> dict[str, Any] | None:
        t0 = time.perf_counter()
        plan = fast_path(text)
        source = "fast"
        if plan is None:
            source = "llm"
            plan = self._llm_plan(text)
        return self.apply(plan, text, source, t0)

    def apply(
        self,
        plan: dict[str, Any] | None,
        text: str,
        source: str,
        t0: float | None = None,
    ) -> dict[str, Any] | None:
        ms = (time.perf_counter() - t0) * 1000.0 if t0 is not None else 0.0
        if not plan:
            self.log(f"BRAIN_SKIP source={source} ms={ms:.0f} text={text!r}")
            return None
        raw = plan
        plan = sanitize_plan(plan) or {"action": "ignore"}
        plan = attach_speak(plan, raw)
        self.log(
            f"BRAIN_{source.upper()} ms={ms:.0f} text={text!r} plan={json.dumps(plan, ensure_ascii=False)}"
        )
        self.dispatch(plan)
        return plan

    def _llm_plan(self, text: str) -> dict[str, Any] | None:
        if not self.allow_llm:
            self.log("BRAIN_NEED_LLM 快路径未命中且 --no-llm")
            return None
        if self.client is None:
            self.log("BRAIN_NEED_KEY 快路径未命中，请在 .env 写入 DEEPSEEK_API_KEY")
            return None
        try:
            return self.client.complete(text)
        except Exception as e:
            self.log(f"BRAIN_LLM_ERR {e}")
            return None

    def speak_async(self, text: str) -> None:
        """Piper 播报与动作并行：不阻塞写命令文件。"""
        text = (text or "").strip()
        if not text:
            return
        say = ROOT / "scripts" / "say.sh"
        if not say.is_file():
            return
        self.log(f"BRAIN_SPEAK {text}")

        def _run() -> None:
            try:
                subprocess.run(
                    ["bash", str(say), text],
                    cwd=str(ROOT),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            except Exception as e:
                self.log(f"BRAIN_SPEAK_ERR {e}")

        th = threading.Thread(target=_run, name="go2-speak", daemon=True)
        self._speak_th = th
        th.start()

    def dispatch(self, plan: dict[str, Any]) -> None:
        with self._lock:
            action = plan.get("action")
            speak = str(plan.get("speak") or "").strip()
            if action != "ignore":
                if self.dry_run:
                    if speak:
                        self.log(f"BRAIN_SPEAK {speak}")
                else:
                    self.speak_async(speak)
            if action == "ignore":
                return
            if action == "stop":
                self.stop_find()
                return
            if action == "find":
                self.start_find(str(plan.get("target") or "chair"))
                return
            if action == "sequence":
                self.send_cmd({"mode": "sequence", "steps": plan["steps"]})
                return
            if action == "code":
                self.dispatch_code(str(plan.get("code") or ""))
                return
            if action == "skill":
                payload = {
                    k: v for k, v in plan.items() if k not in ("action", "speak")
                }
                self.send_cmd(payload)

    def dispatch_code(self, code: str) -> None:
        """跑 Flash 给的 plan()，每产出一步立刻下发，边生成边执行。"""
        n = 0
        for step in self.iter_code_steps(code):
            n += 1
            self.send_cmd(step)
            if n >= MAX_CODE_STEPS:
                break
        if n <= 0:
            self.log("BRAIN_CODE_ERR plan produced 0 steps")
        else:
            self.log(f"BRAIN_CODE_DONE steps={n}")

    def iter_code_steps(self, code: str):
        if not FLASH_CODE_RUNNER.is_file():
            self.log("BRAIN_CODE_ERR runner missing")
            return
        timeout_s = float(os.environ.get("GO2_CODE_TIMEOUT_S", str(CODE_TIMEOUT_S)))
        try:
            proc = subprocess.run(
                [sys.executable, str(FLASH_CODE_RUNNER)],
                cwd=str(ROOT),
                input=code,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except subprocess.TimeoutExpired:
            self.log("BRAIN_CODE_ERR timeout")
            return
        except OSError as e:
            self.log(f"BRAIN_CODE_ERR start {e}")
            return
        err = (proc.stderr or "").strip()
        if proc.returncode != 0:
            if err:
                self.log(f"BRAIN_CODE_ERR {err.splitlines()[-1]}")
            else:
                self.log(f"BRAIN_CODE_ERR rc={proc.returncode}")
            return
        for line in (proc.stdout or "").splitlines():
            step = self._code_line_to_step(line)
            if step:
                yield step

    def _code_line_to_step(self, line: str) -> dict[str, Any] | None:
        line = (line or "").strip()
        if not line:
            return None
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None
        one = sanitize_skill_payload(obj)
        if not one:
            return None
        return clamp_code_step(one)

    def send_cmd(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False)
        if self.dry_run:
            self.log(f"BRAIN_DRY {line}")
            return
        if self._cmd_fp is None:
            self.cmd_file.parent.mkdir(parents=True, exist_ok=True)
            self._cmd_fp = self.cmd_file.open("a", encoding="utf-8", buffering=1)
        self._cmd_fp.write(line + "\n")
        self._cmd_fp.flush()
        if self.remote:
            remote_line = line
            dropped: list[str] = []
            filtered: dict[str, Any] | None = payload
            if filter_payload_for_real is not None:
                filtered, dropped = filter_payload_for_real(payload)
            elif any(
                name in line.lower()
                for name in (
                    "handstand",
                    "legstand",
                    "backflip",
                )
            ):
                dropped = ["<fallback>"]
                filtered = None
            if dropped:
                self.log(
                    f"BRAIN_CMD_REAL_BLOCK skills={dropped} 真机禁止倒立/后空翻，不传输"
                )
            if filtered is None:
                remote_line = None
            elif dropped:
                remote_line = json.dumps(filtered, ensure_ascii=False)
            if remote_line is not None:
                self._send_remote(remote_line)
        self.log(f"BRAIN_CMD {line}")

    def _send_remote(self, line: str) -> None:
        if not self._agent_cmd_sh.is_file():
            self.log(f"BRAIN_CMD_REMOTE_ERR missing {self._agent_cmd_sh}")
            return
        try:
            r = subprocess.run(
                ["bash", str(self._agent_cmd_sh), "send", line],
                capture_output=True,
                text=True,
                timeout=8,
            )
        except Exception as e:
            self.log(f"BRAIN_CMD_REMOTE_ERR {e}")
            return
        if r.returncode != 0:
            err = (r.stderr or r.stdout or "send failed").strip()
            self.log(f"BRAIN_CMD_REMOTE_ERR {err[:240]}")

    def start_find(self, target: str) -> None:
        if self._find_proc is not None and self._find_proc.poll() is None:
            self.log("BRAIN_FIND already running; ignore new find")
            return
        py = ROOT / ".venv_vision" / "bin" / "python"
        if not py.is_file():
            py = Path(sys.executable)
        cmd = [
            str(py),
            str(ROOT / "vision" / "find_and_go.py"),
            "--target",
            target,
            "--camera",
            self.camera,
        ]
        if self.camera == "real" and self.iface:
            cmd.extend(["--iface", self.iface])
        if self.dry_run:
            self.log("BRAIN_DRY find " + " ".join(cmd))
            return
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        self._find_proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        threading.Thread(
            target=self._pump_find,
            args=(self._find_proc,),
            daemon=True,
        ).start()
        self.log(f"BRAIN_FIND pid={self._find_proc.pid} target={target} camera={self.camera}")

    def _pump_find(self, proc: subprocess.Popen) -> None:
        if proc.stdout is None:
            return
        for line in proc.stdout:
            try:
                text = line.decode("utf-8", "replace").rstrip()
            except Exception:
                continue
            if text:
                self.log("[vision] " + text)

    def stop_find(self) -> None:
        proc = self._find_proc
        if proc is None or proc.poll() is not None:
            self._find_proc = None
            return
        try:
            os.killpg(proc.pid, 15)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=2)
        except Exception:
            try:
                os.killpg(proc.pid, 9)
            except Exception:
                proc.kill()
        self.log(f"BRAIN_FIND_STOP pid={proc.pid}")
        self._find_proc = None


def self_test() -> int:
    cases = {
        "停下": ("stop", None),
        "你好": ("ignore", None),
        "往前走一米": None,
        "往后走两秒": None,
        "前进一米再后退一米": None,
        "前进一米之后倒退1米": None,
        "走一米再扭腰": None,
        "找椅子": None,
        "扭腰": None,
        "走一米然后跳一下": None,
        "转一圈找椅子": None,
        "走出正弦足迹": None,
        "画个爱心": None,
    }
    failed = 0
    for text, expect in cases.items():
        got = fast_path(text)
        if expect is None:
            ok = got is None
        else:
            ok = bool(got) and got.get("action") == expect[0]
            if ok and expect[1]:
                ok = got.get("skill") == expect[1]
        status = "OK" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"  {status} {text!r} -> {got}")
    twist = twist_waist_plan()
    want_durs = [0.4, 0.8, 0.8, 0.8, 0.4]
    want_wzs = [0.6, -0.6, 0.6, -0.6, 0.6]
    twist_steps = twist.get("steps") or []
    twist_ok = (
        twist.get("action") == "sequence"
        and [s.get("skill") for s in twist_steps] == ["ts"] * 5
        and [s.get("duration_s") for s in twist_steps] == want_durs
        and [s.get("wz") for s in twist_steps] == want_wzs
        and all(s.get("vx") == 0.0 for s in twist_steps)
    )
    if not twist_ok:
        print(f"  FAIL twist sequence -> {twist}")
        failed += 1
    else:
        print("  OK twist sequence timings")
    sanitized = sanitize_plan(twist_waist_plan())
    if not sanitized or sanitized.get("action") != "sequence" or any(
        s.get("skill") != "ts" for s in sanitized.get("steps") or []
    ):
        print(f"  FAIL sanitize ts -> {sanitized}")
        failed += 1
    else:
        print("  OK sanitize ts")
    speak_plan = attach_speak({"action": "skill", "skill": "trot", "dx": 1.0, "vx": 0.4})
    if speak_plan.get("speak") != "好，往前走":
        print(f"  FAIL default speak -> {speak_plan}")
        failed += 1
    else:
        print(f"  OK default speak -> {speak_plan['speak']}")
    def check(label: str, cond: bool, got: Any = "") -> None:
        nonlocal failed
        if cond:
            print(f"  OK {label}")
        else:
            failed += 1
            print(f"  FAIL {label} -> {got}")

    circle = yaw_spin_plan("绕半圈", 180.0, vx=CIRCLE_VX)
    check(
        "circle walk = wtw vx + yaw_deg 180",
        circle.get("skill") == "wtw"
        and abs(float(circle.get("vx") or 0) - CIRCLE_VX) < 1e-6
        and abs(float(circle.get("yaw_deg") or 0) - 180.0) < 1e-6
        and float(circle.get("wz") or 0) > 0,
        circle,
    )
    spin = in_place_spin_plan("原地自转", None)
    check(
        "timed in-place spin = wtw wz only",
        spin.get("skill") == "wtw"
        and "vx" not in spin
        and "yaw_deg" not in spin
        and abs(float(spin.get("wz") or 0) - SPIN_WZ_FAST) < 1e-6,
        spin,
    )
    turn90 = yaw_spin_plan("原地转圈90度", 90.0)
    check(
        "spin 90deg = wtw yaw_deg 90, vx=0",
        turn90.get("skill") == "wtw"
        and abs(float(turn90.get("yaw_deg") or 0) - 90.0) < 1e-6
        and "vx" not in turn90
        and float(turn90.get("wz") or 0) > 0,
        turn90,
    )
    turn360 = yaw_spin_plan("转一圈", 360.0)
    check(
        "one turn = wtw yaw_deg 360 with stepping (not turn skill)",
        turn360.get("skill") == "wtw"
        and abs(float(turn360.get("yaw_deg") or 0) - 360.0) < 1e-6
        and "vx" not in turn360,
        turn360,
    )
    turncw = yaw_spin_plan("顺时针转180度", 180.0)
    check(
        "clockwise 180 = negative yaw_deg/wz",
        abs(float(turncw.get("yaw_deg") or 0) - (-180.0)) < 1e-6
        and float(turncw.get("wz") or 0) < 0,
        turncw,
    )
    look_up = plan_skill("wtw", pitch=-0.3, duration_s=2.0)
    look_down = plan_skill("wtw", pitch=0.3, duration_s=2.0)
    bow = plan_skill("wtw", pitch=0.3, duration_s=2.5)
    check(
        "pitch signs: 抬头=-, 低头/鞠躬=+",
        float(look_up.get("pitch") or 0) < 0
        and float(look_down.get("pitch") or 0) > 0
        and float(bow.get("pitch") or 0) > 0,
        (look_up, look_down, bow),
    )
    run3 = plan_skill("run_250", dx=3.0, vx=1.2)
    check(
        "run 3m = run_250 dx=3 (auto stop)",
        run3.get("skill") == "run_250"
        and abs(float(run3.get("dx") or 0) - 3.0) < 1e-6,
        run3,
    )
    back_signed = sanitize_plan(
        {
            "action": "sequence",
            "steps": [
                {"skill": "trot", "vx": 0.4, "dx": 1},
                {"skill": "trot", "vx": -0.4, "dx": -1},
            ],
        }
    ) or {}
    back_steps = back_signed.get("steps") or []
    check(
        "sanitize negative dx → +1m backward vx",
        back_signed.get("action") == "sequence"
        and len(back_steps) == 2
        and abs(float(back_steps[0].get("dx") or 0) - 1.0) < 1e-6
        and abs(float(back_steps[1].get("dx") or 0) - 1.0) < 1e-6
        and float(back_steps[1].get("vx") or 0) < 0,
        back_signed,
    )
    back_flip_vx = sanitize_skill_payload({"skill": "trot", "vx": 0.4, "dx": -2}) or {}
    check(
        "negative dx flips missing-sign vx",
        abs(float(back_flip_vx.get("dx") or 0) - 2.0) < 1e-6
        and float(back_flip_vx.get("vx") or 0) < 0,
        back_flip_vx,
    )
    remapped = sanitize_skill_payload({"skill": "turn", "duration_s": 6.0}) or {}
    check(
        "legacy turn remaps to wtw yaw_deg 180",
        remapped.get("skill") == "wtw"
        and abs(float(remapped.get("yaw_deg") or 0) - 180.0) < 1e-6
        and "vx" not in remapped,
        remapped,
    )
    if filter_payload_for_real is None:
        check("import go2_cmd_safety", False, "module missing")
    else:
        blocked, dropped = filter_payload_for_real({"skill": "handstand_timed"})
        check(
            "real block handstand_timed",
            blocked is None and "handstand_timed" in dropped,
            (blocked, dropped),
        )
        blocked, dropped = filter_payload_for_real({"skill": "legstand_timed"})
        check(
            "real block legstand_timed",
            blocked is None and "legstand_timed" in dropped,
            (blocked, dropped),
        )
        blocked, dropped = filter_payload_for_real({"skill": "backflip"})
        check(
            "real block backflip",
            blocked is None and "backflip" in dropped,
            (blocked, dropped),
        )
        allowed, dropped = filter_payload_for_real({"skill": "trot", "dx": 1})
        check(
            "real allow trot",
            allowed is not None and not dropped,
            (allowed, dropped),
        )
        mixed, dropped = filter_payload_for_real(
            {
                "mode": "sequence",
                "steps": [
                    {"skill": "trot", "dx": 1},
                    {"skill": "handstand_timed"},
                    {"skill": "hop"},
                ],
            }
        )
        mixed_skills = [
            str(s.get("skill") or "")
            for s in (mixed or {}).get("steps") or []
            if isinstance(s, dict)
        ]
        check(
            "real strip handstand from sequence",
            mixed is not None
            and mixed_skills == ["trot", "hop"]
            and "handstand_timed" in dropped,
            (mixed, dropped, mixed_skills),
        )
    sane = sanitize_skill_payload({"skill": "wtw", "yaw_deg": 99999}) or {}
    check("yaw_deg clamped to 1080", abs(float(sane.get("yaw_deg") or 0) - 1080.0) < 1e-6, sane)
    speak_llm = attach_speak(
        {"action": "skill", "skill": "hop"},
        {"action": "skill", "skill": "hop", "speak": "好，蹦两下"},
    )
    if speak_llm.get("speak") != "好，蹦两下":
        print(f"  FAIL llm speak -> {speak_llm}")
        failed += 1
    else:
        print(f"  OK llm speak -> {speak_llm['speak']}")
    sine = "\n".join(
        [
            "def plan():",
            "    n=4",
            "    for i in range(n):",
            "        vy=0.22*math.sin(2*math.pi*i/8)",
            "        emit(skill='trot', vx=0.35, vy=vy, duration_s=0.4)",
        ]
    )
    proc = subprocess.run(
        [sys.executable, str(FLASH_CODE_RUNNER)],
        input=sine,
        capture_output=True,
        text=True,
        timeout=3,
        check=False,
    )
    steps = [json.loads(x) for x in proc.stdout.splitlines() if x.strip()]
    if proc.returncode != 0 or len(steps) != 4 or steps[0].get("skill") != "trot":
        print(f"  FAIL sine code rc={proc.returncode} n={len(steps)} err={proc.stderr!r}")
        failed += 1
    else:
        print(f"  OK sine code steps={len(steps)}")
    bad = "import os\ndef plan():\n    emit(skill='trot', vx=0.4, duration_s=0.4)\n"
    proc = subprocess.run(
        [sys.executable, str(FLASH_CODE_RUNNER)],
        input=bad,
        capture_output=True,
        text=True,
        timeout=3,
        check=False,
    )
    if proc.returncode != 2:
        print(f"  FAIL reject import rc={proc.returncode} err={proc.stderr!r}")
        failed += 1
    else:
        print("  OK reject import")
    return failed


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        n = self_test()
        raise SystemExit(n)
    raise SystemExit("use scripts/voice_agent.py or scripts/start_voice_agent.sh")
