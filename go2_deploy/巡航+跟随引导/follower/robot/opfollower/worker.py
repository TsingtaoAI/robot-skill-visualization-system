"""Atomic writer shared with observation."""
import os, time
from pathlib import Path

def atomic(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes(data)
    # Windows may hold a short-lived read handle during a browser poll.
    for attempt in range(5):
        try:os.replace(tmp,path);return
        except PermissionError:
            if attempt==4:raise
            time.sleep(.01)


