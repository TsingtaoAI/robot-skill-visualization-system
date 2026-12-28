"""Observation JSON writes, retaining private credential file permissions."""

import json, os, secrets
from pathlib import Path


def atomic(path, data, private=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + secrets.token_hex(4) + ".tmp")
    fd = os.open(
        str(temp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 384 if private else 420
    )
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        temp.replace(path)
    finally:
        try:
            temp.unlink()
        except OSError:
            pass
