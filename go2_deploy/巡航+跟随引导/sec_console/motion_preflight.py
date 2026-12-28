"""Read-only vendor service check. Does not select modes or command posture."""
import json
from .storage import ApiError
from .transport import python_command

PROBE = """
import json
from pathlib import Path
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.go2.robot_state.robot_state_client import RobotStateClient
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
ChannelFactoryInitialize(0, 'eth0')
state = RobotStateClient()
state.SetTimeout(3)
state.Init()
service_code, services = state.ServiceList()
switcher = MotionSwitcherClient()
switcher.SetTimeout(3)
switcher.Init()
mode_code, mode = switcher.CheckMode()
print('SEC_MOTION_STATE=' + json.dumps(dict(
    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
    service_code=service_code, mode_code=mode_code, mode=mode,
    services=[dict(name=s.name, status=s.status) for s in (services or [])])))
"""
ENV = ("unset CYCLONEDDS_URI; export "
       "LD_LIBRARY_PATH=/home/unitree/cyclonedds_ws/install/cyclonedds/lib "
       "PYTHONPATH=/home/unitree/.local/lib/python3.8/site-packages "
       "ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0; ")


def validate_motion_state(value, expected_boot=None):
    if not isinstance(value, dict) or not value.get("boot_id"):
        raise ApiError(409, "motion_state_unavailable", "未取得机器狗运动服务状态，请稍后重试")
    if expected_boot and value["boot_id"] != expected_boot:
        raise ApiError(409, "robot_rebooted", "机器狗已重启，请结束旧任务后重新启动定位")
    mode = value.get("mode") or {}
    services = {s["name"]: s["status"] for s in value.get("services", [])}
    # Unitree ServiceList uses 0 for running, 1 for stopped on this Go2.
    ready = (value.get("service_code") == 0 and value.get("mode_code") == 0
             and mode.get("name") == "mcf" and services.get("mcf") == 0
             and all(services.get(name) == 1 for name in ("sport_mode", "advanced_sport", "ai_sport")))
    if not ready:
        raise ApiError(409, "motion_mode_not_ready",
                       "机器狗未处于 SEC 已验证的 MCF 运动模式，请先结束动作演示并恢复常规模式；系统不会自动切换模式")
    return value


def check_motion_mode(robot, expected_boot=None):
    try:
        output = robot.ssh(ENV + python_command(PROBE), timeout=12).decode()
        rows = [line.split("=", 1)[1] for line in output.splitlines()
                if line.startswith("SEC_MOTION_STATE=")]
        value = json.loads(rows[-1]) if rows else {}
    except Exception as exc:
        raise ApiError(409, "motion_state_unavailable", "运动服务状态读取失败，请检查机器狗连接后重试") from exc
    return validate_motion_state(value, expected_boot)
