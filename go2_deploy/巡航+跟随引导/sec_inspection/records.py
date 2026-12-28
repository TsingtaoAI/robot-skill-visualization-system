"""Observation manifests and permanent photo deletion; no robot or HTTP access."""

import json
import time
from pathlib import Path
from .files import atomic
from .library import ObservationLibrary, delete_record
from .photo_store import delete_photos, reconcile_interrupted


class ObservationRecords:
    def __init__(self, root):
        self.root = Path(root)
        self.library = ObservationLibrary(self.root)

    def manifest(self, obs, nav, default_shots):
        folder = self.root / obs["id"]
        folder.mkdir(exist_ok=True)
        p = folder / "manifest.json"
        if p.exists():
            return folder, json.loads(p.read_text())
        m = dict(
            id=obs["id"],
            run_id=obs["run_id"],
            session_id=(nav.get("current") or {}).get("id"),
            waypoint=obs["goal"],
            lap=obs.get("lap", 1),
            started_at=time.time(),
            photos=[],
            status="capturing",
            description=None,
            warnings=[],
            coverage_complete=False,
            planned_shots=obs.get("total", default_shots),
        )
        atomic(p, m)
        return folder, m

    def delete(self, identifier, files):
        try:
            return delete_photos(self.root, identifier, files)
        finally:
            self.library.invalidate()

    def delete_record(self, identifier):
        try:
            return delete_record(self.root, identifier)
        finally:
            self.library.invalidate()

    def page(self, query=None):
        return self.library.page(query)

    def reconcile(self, nav, busy_ids):
        return reconcile_interrupted(self.root, nav, busy_ids)
