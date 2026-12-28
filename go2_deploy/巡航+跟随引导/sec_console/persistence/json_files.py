"""JSON encoding and replacement, retaining the existing on-disk format."""

import json
from pathlib import Path
import uuid


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
    finally:
        # A failed write/replace must not leave a misleading pending update.
        # Preserve the original exception if cleanup itself is not possible.
        try:
            temporary.unlink()
        except OSError:
            pass
