"""Read and validate service configuration before starting workers or sockets."""

import copy
import json
from pathlib import Path, PurePosixPath
import re


class ConfigError(ValueError):
    """Configuration error that never includes a supplied field value."""


def text_field(value, field):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ConfigError("配置字段 %s 必须是非空字符串" % field)
    return value


def port_field(value, field):
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not 1 <= value <= 65535:
        raise ConfigError("配置字段 %s 必须是 1–65535 的整数端口" % field)
    return value


def validate_config(value, role):
    if role not in ("console", "camera", "voice", "inspection"):
        raise ConfigError("未知服务配置类型")
    if not isinstance(value, dict):
        raise ConfigError("服务配置必须是 JSON 对象")
    config = copy.deepcopy(value)
    robot = config.get("robot")
    if not isinstance(robot, dict):
        raise ConfigError("缺少 robot 配置对象")
    host = text_field(robot.get("ssh_host"), "robot.ssh_host")
    if host.startswith("-") or not re.fullmatch(r"[A-Za-z0-9_.@:%\[\]-]+", host):
        raise ConfigError("robot.ssh_host 必须是 SSH 主机名或 user@host")
    remote = text_field(robot.get("remote_root"), "robot.remote_root")
    path = PurePosixPath(remote)
    if not path.is_absolute() or ".." in path.parts or "nav_thesis_sec" not in path.parts:
        raise ConfigError("robot.remote_root 必须位于机载 nav_thesis_sec 目录内")
    text_field(config.get("bind", "0.0.0.0"), "bind")
    text_field(config.get("public_host", "127.0.0.1"), "public_host")
    if role in ("console", "camera"):
        if "port" in config:
            config["port"] = port_field(config["port"], "port")
        text_field(config.get("data_dir", "data"), "data_dir")
        directories = config.get("import_dirs", [])
        if not isinstance(directories, list):
            raise ConfigError("import_dirs 必须是目录列表")
        for directory in directories:
            text_field(directory, "import_dirs")
    else:
        text_field(config.get("public_host"), "public_host")
        text_field(config.get("token_file"), "token_file")
    if role == "voice":
        for name in ("port", "console_port", "tts_port"):
            config[name] = port_field(config.get(name), name)
    if "clock_sync" in config:
        clock = config["clock_sync"]
        if not isinstance(clock, dict) or type(clock.get("enabled", False)) is not bool:
            raise ConfigError("clock_sync.enabled 必须是布尔值")
    # Leave optional keys and path resolution rules intact for old configs.
    return config


def load_config(path, role):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise ConfigError("无法读取服务配置或 JSON 格式错误") from None
    return validate_config(value, role)
