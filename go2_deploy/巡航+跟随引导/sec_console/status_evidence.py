"""Public status is evidence, not a replay of the last task's cached state."""

from pathlib import PurePosixPath
from sec_common.telemetry import finite_age


def session_matches(current, remote_root):
    if not current or not remote_root or current.get("id") in (None, "", ".", ".."):
        return False
    return current.get("session") == str(
        PurePosixPath(remote_root) / "live_sessions" / str(current.get("id", ""))
    ) and PurePosixPath(str(current.get("id", ""))).name == current.get("id")


def navigation_evidence(current, snapshot, age, received, boot_id, remote_root):
    current = current or {}
    source = "robot" if received is not None else "cache" if snapshot else "none"
    ended = current.get("ended_reason")
    if ended:
        freshness, reason = "invalidated", {
            "robot_rebooted": "机器狗已重启，旧任务已失效；请重新定位",
            "source_mismatch": "缓存属于其他程序目录，不能作为当前任务",
            "close_requested": "已发送结束定位请求；尚未取得机载结束确认",
        }.get(ended, "旧任务已失效")
    elif not current:
        freshness, reason = "none", "本工作台没有当前定位任务"
    elif received is None:
        freshness, reason = "unverified", "仅有本地记录，等待机载状态核实"
    elif not session_matches(current, remote_root) or snapshot.get("session_id") != current.get("id"):
        freshness, reason = "unverified", "状态来源或会话不匹配，等待核实"
    elif not boot_id or boot_id != current.get("robot_boot_id"):
        freshness, reason = "unverified", "机器狗启动编号尚未核实，不能沿用旧任务状态"
    elif not finite_age(age) or age > 5:
        freshness, reason = "stale", "导航数据已过期，当前位置、定位和运动状态未知"
    else:
        freshness, reason = "fresh", "已核实同一程序目录、会话和启动编号的机载状态"
    return dict(source=source, freshness=freshness, reason=reason, age_s=age,
                session_id=current.get("id"), robot_boot_id=boot_id,
                remote_root=remote_root)
