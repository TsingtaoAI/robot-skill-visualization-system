"""Mutable state of one SEC navigation run, owned only by nav_runtime.

ROS callbacks and mission transitions share this explicit object. No worker,
ROS import, SDK command or independent motion owner is created here. Values are
assigned at the same points as the former main() locals.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set


@dataclass
class MissionContext:
    arrival_retries: int = 0
    arrival: Any = None
    arrival_result: Any = None
    body: Optional[Dict[str, Any]] = None
    cancel_preview: Optional[Callable] = None
    correction_barrier: Any = None
    correction_result: Any = None
    correction_review: Any = None
    drive_path: Optional[Path] = None
    endpoint_review: Any = None
    event: Optional[Callable] = None
    handle: Any = None
    inspection_config: Optional[Dict[str, Any]] = None
    last_cmd: Optional[List[float]] = None
    last_cmd_time: Optional[float] = None
    local: Optional[Dict[str, Any]] = None
    localization_pause: Any = None
    motion_progress: Any = None
    network_pause: Any = None
    observation: Any = None
    observed_goals: Optional[Set] = None
    passage: Any = None
    patrol: Any = None
    plan: Optional[Dict[str, Any]] = None
    position_latched: Optional[bool] = None
    recovery: Any = None
    recovery_kind: Optional[str] = None
    result: Any = None
    root: Optional[Path] = None
    run_id: Optional[str] = None
    send_spin: Optional[Callable] = None
    speeds: Optional[Dict[str, Any]] = None
    state: Optional[Dict[str, Any]] = None
    terminal_retries: Optional[int] = None
    terminal_spin: Any = None
    tracking_monitor: Any = None
