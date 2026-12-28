"""Existing console routes separated from HTTP parsing and application startup.

ConsoleApi receives the existing services; it never constructs them. Calls keep
those services' locking, command order, return values and failure semantics.
"""

import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, TYPE_CHECKING

from ..robot import ACTIVE_PHASES
from ..resume import resume_info
from ..storage import ApiError

if TYPE_CHECKING:
    from ..robot import Robot
    from ..storage import Store

CAPABILITIES = dict(
    map_editing="available",
    mapping="available",
    mapping_resume="available",
    map_library="available",
    waypoint_editing="available",
    route_editing="available",
    localization="available",
    path_planning="available",
    navigation="available",
    motion_control="available",
    patrol="available",
)


@dataclass(frozen=True)
class Response:
    """An HTTP result; serializing and writing it belongs to the HTTP adapter."""

    status: int
    value: Any
    kind: str = "application/json"
    filename: Optional[str] = None


@dataclass(frozen=True)
class ConsoleApi:
    """Dependencies for the existing, already-authenticated console routes."""

    store: "Store"
    robot: "Robot"
    base: Path
    web: Path
    token: str
    logs: Any = None
    connection: Any = None
    trajectory: Any = None

    def dispatch(self, method: str, path: str, body: Optional[dict]) -> Response:
        if path.startswith('/api/follow/') and self.trajectory is not None:
            return Response(*self.trajectory.handle(method, path, body))
        return self._dispatch_standard(method, path, body)

    def _dispatch_standard(self, method: str, path: str, body: Optional[dict]) -> Response:
        """Existing business logic and scheduling remain unchanged."""
        store, robot = self.store, self.robot
        base, web, token = self.base, self.web, self.token
        parts = path.strip("/").split("/")
        if self.connection is not None and method != "GET" and path not in (
            "/api/connection", "/api/runtime-logs/query", "/api/navigation/heartbeat",
            "/api/navigation/stop", "/api/localization/stop", "/api/scan/stop-save",
        ):
            connection_state = self.connection.status()
            if connection_state["busy"] and connection_state["job"].get("action") == "apply":
                raise ApiError(409, "connection_updating", "正在更新连接地址，请完成后再启动任务")
        if method == "GET" and path in (
            "/",
            "/app.js",
            "/state.js",
            "/map-library.js",
            "/map-interaction.js",
            "/waypoints.js",
            "/map-actions.js",
            "/telemetry.js",
            "/shell.js",
            "/camera-preview.js",
            "/waypoint-heading.js",
            "/api-client.js",
            "/map-render.js",
            "/map-edit.js",
            "/nav.js",
            "/style.css",
            "/runtime-logs.js",
            "/runtime-logs.css",
            "/connection-ui.js",
            "/connection-ui.css",
            "/follow",
            "/follow-entry.js",
            "/follow-observation.js",
        ):
            p = web / ({"/": "index.html", "/follow": "follow.html"}.get(path, path.lstrip("/")))
            raw = p.read_bytes()
            if path in ("/", "/follow"):
                raw = raw.replace(b"__TOKEN__", token.encode())
            return Response(
                200,
                raw,
                (
                    "text/html; charset=utf-8"
                    if path in ("/", "/follow")
                    else (
                        "text/javascript; charset=utf-8"
                        if path.endswith(".js")
                        else "text/css; charset=utf-8"
                    )
                ),
            )
        if path == "/api/capabilities" and method == "GET":
            return Response(200, CAPABILITIES)
        if path == "/api/navigation/status" and method == "GET":
            return Response(200, robot.navigation.status())
        if path == "/api/navigation/guidance-stop" and method == "POST":
            if body.get("session_id") != (robot.navigation.current or {}).get("id"):
                raise ApiError(409, "stale_navigation", "定位会话已变化")
            return Response(200, robot.navigation.request("guidance_stop", dict(run_id=body.get("run_id"), guidance_id=body.get("guidance_id"))))
        if path == "/api/navigation/display" and method == "GET":
            return Response(200, robot.navigation.display_status())
        if path == "/api/status" and method == "GET":
            return Response(200, robot.status())
        if path == "/api/connection" and self.connection is not None:
            if method == "GET":
                return Response(200, self.connection.status())
            if method == "POST":
                return Response(202, self.connection.start(body or {}))
        if path == "/api/runtime-logs/query" and method == "POST":
            if self.logs is None:
                raise ApiError(503, "logs_unavailable", "日志服务尚未启用")
            return Response(200, self.logs.query(body or {}))
        if path == "/api/live/grid" and method == "GET":
            with robot.lock:
                m = (robot.snapshot or {}).get("map")
            if m is None:
                raise ApiError(404, "no_live_map", "正在等待第一张实时地图")
            return Response(200, m)
        if path == "/api/maps" and method == "GET":
            return Response(200, dict(maps=store.list()))
        if len(parts) >= 3 and parts[:2] == ["api", "maps"]:
            mid = parts[2]
            if len(parts) == 3:
                if method == "GET":
                    return Response(200, store.get(mid))
                if method == "PATCH":
                    return Response(200, store.rename(mid, body.get("name")))
                if method == "DELETE":
                    with robot.lock:
                        if (
                            robot.navigation.active()
                            and robot.navigation.current["map_id"] == mid
                        ):
                            raise ApiError(
                                409, "navigation_active", "请先结束这张地图的导航定位"
                            )
                        if (
                            robot.current
                            and mid
                            in (robot.current["id"], robot.current.get("parent_map_id"))
                            and (robot.current.get("phase") in ACTIVE_PHASES)
                        ):
                            raise ApiError(
                                409,
                                "scan_active",
                                "这张地图仍在采集或归档，请先完成停止并保存",
                            )
                        result = store.delete(mid, body.get("revision"))
                    return Response(200, result)
            if len(parts) == 4:
                resource = parts[3]
                if resource == "edit" and method == "POST":
                    with robot.lock:
                        if robot.navigation.active():
                            raise ApiError(
                                409, "navigation_active", "请先结束定位，再清理地图"
                            )
                        if (
                            robot.current
                            and robot.current.get("phase") in ACTIVE_PHASES
                        ):
                            raise ApiError(
                                409, "scan_active", "请先完成停止并保存，再清理地图"
                            )
                        result = store.edit_grid(mid, body)
                    return Response(201, result)
                if resource == "resume-info" and method == "GET":
                    return Response(200, resume_info(store, mid))
                if resource == "grid" and method == "GET":
                    return Response(200, store.grid(mid))
                if resource == "waypoints":
                    if method == "GET":
                        return Response(200, store.waypoints(mid))
                    if method == "PUT":
                        if robot.navigation.status().get("motion_enabled"):
                            raise ApiError(
                                409, "navigation_active", "请先停止导航再编辑航点"
                            )
                        return Response(200, store.save_waypoints(mid, body))
                if resource == "download" and method == "GET":
                    buf = io.BytesIO()
                    with store.lock, zipfile.ZipFile(
                        buf, "w", zipfile.ZIP_DEFLATED
                    ) as z:
                        for name in [
                            "map.pgm",
                            "map.yaml",
                            "map.png",
                            "manifest.json",
                            "waypoints.json",
                            "occupancy_grid.json",
                            "save_report.json",
                            "edit_report.json",
                        ]:
                            p = store.path(mid) / name
                            if p.is_file():
                                z.write(p, name)
                    return Response(
                        200, buf.getvalue(), "application/zip", mid + ".zip"
                    )
        if path == "/api/scan/start" and method == "POST":
            return Response(202, robot.start(body.get("name", "新建地图")))
        if path == "/api/scan/stop-save" and method == "POST":
            return Response(202, robot.stop_save())
        if path == "/api/scan/resume" and method == "POST":
            return Response(202, robot.resume(body))
        if path == "/api/scan/resume/relocalize" and method == "POST":
            return Response(202, robot.relocalize_resume(body))
        if path == "/api/scan/resume/confirm" and method == "POST":
            return Response(
                202,
                robot.confirm_resume(body.get("session_id"), body.get("generation")),
            )
        if path == "/api/localization/hint" and method == "POST":
            return Response(200, robot.navigation.hint(body.get("map_id")))
        if path == "/api/localization/icp" and method == "POST":
            return Response(200, robot.navigation.request("icp_preview"))
        if path == "/api/localization/start" and method == "POST":
            return Response(202, robot.navigation.start_localization(body))
        if path == "/api/localization/stop" and method == "POST":
            return Response(200, robot.navigation.stop(close=True))
        if path == "/api/navigation/settings" and method == "GET":
            return Response(200, robot.navigation.speed_settings())
        if path == "/api/navigation/settings" and method == "PUT":
            return Response(200, robot.navigation.save_speed_settings(body))
        if path == "/api/patrol/plan" and method == "POST":
            return Response(200, robot.navigation.plan_patrol(body))
        if path == "/api/navigation/plan" and method == "POST":
            return Response(200, robot.navigation.plan(body))
        if path == "/api/navigation/turn-plan" and method == "POST":
            return Response(200, robot.navigation.plan_turn(body))
        if path == "/api/navigation/start" and method == "POST":
            return Response(200, robot.navigation.move(body))
        if path == "/api/navigation/resume" and method == "POST":
            return Response(200, robot.navigation.resume(body))
        if path == "/api/navigation/stop" and method == "POST":
            return Response(200, robot.navigation.stop())
        if path == "/api/navigation/heartbeat" and method == "POST":
            return Response(200, robot.navigation.heartbeat(body))
        if path == "/api/robot/stand" and method == "POST":
            return Response(200, robot.navigation.request("stand"))
        if path == "/api/schema" and method == "GET":
            return Response(200, json.loads((base / "api_schema.json").read_text()))
        raise ApiError(404, "not_found", "接口不存在")
