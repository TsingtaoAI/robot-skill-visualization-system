"""Read-only observation index and bounded, permanent record removal.

No navigation, robot, camera or credential dependencies. The service owns the
lock and verifies active-task exclusion before calling destructive operations.
"""
import copy
import json
import math
import re
import time
from pathlib import Path

IDENTIFIER = re.compile(r"obs_[0-9a-f]{20}")
PHOTO = re.compile(r"view_0[0-5]\.jpg")


def record_path(root, identifier):
    root = Path(root).resolve()
    if not isinstance(identifier, str) or not IDENTIFIER.fullmatch(identifier):
        raise ValueError("观察记录标识无效")
    folder = root / identifier
    if folder.is_symlink() or folder.resolve().parent != root:
        raise ValueError("观察记录路径无效")
    manifest = folder / "manifest.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("观察记录不存在，请刷新列表")
    return folder, manifest


def delete_record(root, identifier):
    """Validate every entry first; never recurse or remove unrelated files."""
    folder, manifest = record_path(root, identifier)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    recorded = {p["file"] for p in data.get("photos", [])}
    if any(not isinstance(n, str) or not PHOTO.fullmatch(n) for n in recorded):
        raise ValueError("记录中的照片文件名无效")
    entries = list(folder.iterdir())
    for item in entries:
        if item.is_symlink() or not item.is_file():
            raise ValueError("记录含非普通文件，未删除")
        if item.name != "manifest.json" and item.name not in recorded:
            raise ValueError("记录含未登记文件，未删除；请检查记录")
    # Reuse photo deletion's finally block: if unlink fails midway the manifest
    # still describes the remaining photos, so retry does not lose track of them.
    if recorded:
        from .photo_store import delete_photos
        result = delete_photos(root, identifier, sorted(recorded))
        count = len(result["deleted"])
    else:
        count = 0
    manifest.unlink()
    folder.rmdir()
    return dict(id=identifier, deleted_photos=count, permanent=True)


class ObservationLibrary:
    """Small metadata cache; images remain on disk and are loaded on demand."""
    def __init__(self, root):
        self.root = Path(root)
        self.cache = {}
        self.checked_at = None

    def invalidate(self):
        self.checked_at = None

    def refresh(self):
        now = time.monotonic()
        if self.checked_at is not None and now - self.checked_at < 2:
            return
        updated = {}
        for path in self.root.glob("obs_*/manifest.json"):
            if not IDENTIFIER.fullmatch(path.parent.name) or path.parent.is_symlink() or path.is_symlink():
                continue
            try:
                stat = path.stat()
                version = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
                old = self.cache.get(path.parent.name)
                if old and old[0] == version:
                    updated[path.parent.name] = old
                    continue
                record = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(record, dict) or record.get("id") != path.parent.name:
                    continue
                if not isinstance(record.get("photos", []), list):
                    continue
                updated[path.parent.name] = (version, record)
            except (OSError, ValueError):
                continue
        self.cache = updated
        self.checked_at = now

    @staticmethod
    def started(record):
        value = record.get("started_at", 0)
        return value if type(value) in (int, float) and math.isfinite(value) else 0

    def page(self, query=None):
        query = query or {}
        try:
            page, size = int(query.get("page", 1)), int(query.get("page_size", 12))
        except (ValueError, TypeError):
            raise ValueError("分页参数无效")
        if page < 1 or not 1 <= size <= 24:
            raise ValueError("分页参数无效")
        search = query.get("q", "")
        status = query.get("status", "all")
        if not isinstance(search, str) or len(search) > 100:
            raise ValueError("搜索内容过长")
        if status not in ("all", "photos", "incomplete", "empty"):
            raise ValueError("记录筛选无效")
        self.refresh()
        records = sorted((v[1] for v in self.cache.values()),
                         key=lambda r: (self.started(r), r["id"]), reverse=True)
        total_records = len(records)
        total_photos = sum(len(r.get("photos", [])) for r in records)
        search = search.strip().casefold()
        selected = []
        for record in records:
            name = str((record.get("waypoint") or {}).get("name", ""))
            if search and search not in (name + " " + str(record.get("run_id", ""))).casefold():
                continue
            photos = record.get("photos", [])
            if status == "photos" and not photos or status == "empty" and photos:
                continue
            if status == "incomplete" and record.get("status") not in ("interrupted", "partial", "failed"):
                continue
            selected.append(record)
        pages = max(1, (len(selected) + size - 1) // size)
        page = min(page, pages)
        return dict(items=copy.deepcopy(selected[(page - 1) * size:page * size]),
                    page=page, pages=pages, page_size=size, total=len(selected),
                    total_records=total_records, total_photos=total_photos)
