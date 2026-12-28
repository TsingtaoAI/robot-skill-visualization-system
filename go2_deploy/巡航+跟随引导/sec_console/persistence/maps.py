"""Map archive operations with the console's existing locking and file schema.

The repository owns its paths/cache/lock. Waypoint validation is delegated to a
pure function. Map editing keeps its existing implementation and lazy import.
"""

import hashlib
from pathlib import Path
import shutil
import tempfile
import threading
import time

from .errors import ApiError, identifier
from .json_files import atomic, read_json
from .waypoints import prepare_document


SAVED_MAP_FILES = (
    "map.pgm", "map.yaml", "map.png", "occupancy_grid.json", "save_report.json",
    "slam_graph.data", "slam_graph.posegraph",
)


class MapRepository:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.maps = self.root / "maps"
        self.maps.mkdir(parents=True, exist_ok=True)
        self.trash = self.root / "deleted_maps"
        self.trash.mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.grid_cache = {}

    def path(self, map_id):
        path = self.maps / identifier(map_id)
        if not (path / "manifest.json").is_file():
            raise ApiError(404, "map_not_found", "没有找到这张地图")
        return path

    def get(self, map_id):
        with self.lock:
            return read_json(self.path(map_id) / "manifest.json")

    def list(self):
        with self.lock:
            return sorted([read_json(path) for path in self.maps.glob("*/manifest.json")],
                          key=lambda item: item["created_at"], reverse=True)

    def grid(self, map_id):
        with self.lock:
            if map_id not in self.grid_cache:
                self.grid_cache[map_id] = read_json(self.path(map_id) / "occupancy_grid.json")
            return self.grid_cache[map_id]

    def import_saved(self, directory, map_id, name=None):
        source = Path(directory)
        identifier(map_id)
        with self.lock:
            # The recycled archive is also a persistent no-reimport marker.
            if (self.trash / map_id).exists():
                return None
            if (self.maps / map_id / "manifest.json").exists():
                return self.get(map_id)
            grid = read_json(source / "occupancy_grid.json")
            report = read_json(source / "save_report.json")
            if len(grid["data"]) != grid["w"] * grid["h"]:
                raise ApiError(422, "invalid_map", "地图栅格数量不匹配")
            target = self.maps / map_id
            if target.exists() or target.is_symlink():
                raise ApiError(409, "incomplete_map_archive", "同编号地图目录不完整，已保留原目录，请先检查")
            imports = self.root / "imports"
            imports.mkdir(exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix="map_import_", dir=str(imports)))
            try:
                for filename in SAVED_MAP_FILES:
                    if (source / filename).is_file():
                        shutil.copy2(source / filename, stage / filename)
                meta = dict(
                    id=map_id, name=(name or "已保存地图")[:80],
                    created_at=report.get("saved_at", time.time()),
                    width=grid["w"], height=grid["h"], resolution=grid["resolution"],
                    origin=grid["origin"], source_session=report.get("session"),
                    grid_sha256=hashlib.sha256((stage / "occupancy_grid.json").read_bytes()).hexdigest(),
                    waypoint_count=0, navigation_ready=False,
                )
                if report.get("parent_map_id"):
                    meta.update(parent_map_id=identifier(report["parent_map_id"]),
                                waypoints_require_revalidation=True)
                atomic(stage / "waypoints.json", dict(revision=0, waypoints=[],
                                                       route=dict(waypoint_ids=[], loop=False)))
                atomic(stage / "manifest.json", meta)
                # The map becomes visible only once all archive files exist.
                # This repository remains single-service, like the old Store.
                if target.exists() or target.is_symlink():
                    raise ApiError(409, "incomplete_map_archive", "同编号地图目录已变化，请重新加载")
                stage.rename(target)
                return meta
            finally:
                # Only remove this operation's freshly allocated staging path.
                # Power loss may leave a stage, but never a listed half-map.
                if stage.exists():
                    shutil.rmtree(stage, ignore_errors=True)

    def edit_grid(self, map_id, body):
        from ..map_editing import save_edited_map
        return save_edited_map(self, map_id, body)

    def rename(self, map_id, name):
        if not isinstance(name, str) or not name.strip() or len(name) > 80:
            raise ApiError(422, "invalid_name", "地图名称需为 1–80 个字符")
        with self.lock:
            meta = self.get(map_id)
            meta["name"] = name.strip()
            atomic(self.path(map_id) / "manifest.json", meta)
            return meta

    def delete(self, map_id, revision):
        identifier(map_id)
        with self.lock:
            path = self.path(map_id)
            if type(revision) is not int or revision != self.waypoints(map_id)["revision"]:
                raise ApiError(409, "revision_conflict", "航点可能已更新，请刷新地图后再删除")
            target = self.trash / map_id
            if (path.is_symlink() or path.resolve().parent != self.maps.resolve()
                    or self.maps.is_symlink() or self.trash.is_symlink()):
                raise ApiError(409, "unsafe_map_path", "地图目录异常，已取消删除")
            if target.exists():
                raise ApiError(409, "already_recycled", "回收目录已有同编号地图，已取消删除")
            path.rename(target)
            self.grid_cache.pop(map_id, None)
            return dict(id=map_id, deleted=True, recoverable=True)

    def waypoints(self, map_id):
        with self.lock:
            return read_json(self.path(map_id) / "waypoints.json")

    def save_waypoints(self, map_id, body):
        with self.lock:
            old = self.waypoints(map_id)
            if type(body.get("revision")) is not int or body["revision"] != old["revision"]:
                raise ApiError(409, "revision_conflict", "航点已被其他页面更新，请重新加载后编辑")
            saved = prepare_document(body, self.grid(map_id), old["revision"] + 1)
            atomic(self.path(map_id) / "waypoints.json", saved)
            meta = self.get(map_id)
            meta["waypoint_count"] = len(saved["waypoints"])
            atomic(self.path(map_id) / "manifest.json", meta)
            return saved
