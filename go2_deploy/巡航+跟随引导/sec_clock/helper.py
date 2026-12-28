"""Root-installed, stdin-only clock helper. Standard library only; no ROS imports."""
import contextlib
import fcntl
import json
import math
import os
from pathlib import Path
import stat
import sys
import time

REVISION = "lan_clock_v1"
CONFIG = Path("/etc/sec-clock.json")
STATE = Path("/var/lib/sec-clock/last_sync.json")

def probe():
    return dict(revision=REVISION, boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                monotonic=time.monotonic(), wall_time=time.time())

def target_time(request, now, boot_id):
    if request.get("boot_id") != boot_id:
        raise ValueError("robot_rebooted")
    reference = request.get("reference_monotonic")
    epoch = request.get("reference_unix")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in (reference, epoch)):
        raise ValueError("invalid_time")
    elapsed = now - reference
    if not 0 <= elapsed <= 10:
        raise ValueError("expired_clock_sample")
    target = epoch + elapsed
    if not 1704067200 <= target <= 4102444800:
        raise ValueError("implausible_source_clock")
    return target

def navigation_processes(proc=Path("/proc")):
    busy = []
    nodes = {"amcl", "planner_server", "controller_server", "bt_navigator",
             "recoveries_server", "async_slam_toolbox_node", "sync_slam_toolbox_node",
             "sport_client", "sport_client.py"}
    for p in proc.iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid():
            continue
        try:
            args = (p / "cmdline").read_bytes().decode(errors="replace").strip("\0").split("\0")
            if not args or not args[0]:
                continue
            if (any(a in ("sec_slam2d.nav_runtime", "sec_slam2d.live_map", "sec_slam2d.nav_gate") for a in args)
                    or any("/nav_patrol/" in a for a in args)
                    or any(Path(a).name in nodes for a in args[:3])):
                busy.append(int(p.name))
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            raise ValueError("cannot_verify_process_ownership")
    return busy

@contextlib.contextmanager
def idle_locks(root):
    # Live mapper and motion gate hold these same kernel locks for their lifetime.
    with contextlib.ExitStack() as stack:
        for name in ("live.lock", "motion.lock"):
            path = root / "live_sessions" / name
            try:
                fd = os.open(str(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            except FileNotFoundError:
                continue
            stream = stack.enter_context(os.fdopen(fd, "rb"))
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("invalid_session_lock")
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("navigation_or_mapping_active")
        busy = navigation_processes()
        if busy:
            raise ValueError("navigation_processes_active:" + ",".join(map(str, busy)))
        yield

def apply(request, root, state_path=STATE):
    if os.geteuid() != 0:
        raise PermissionError("root_helper_not_installed")
    with idle_locks(root):
        before = probe()
        target = target_time(request, time.monotonic(), before["boot_id"])
        offset = target - time.time()
        changed = abs(offset) >= .05
        if changed:
            time.clock_settime(time.CLOCK_REALTIME, target)
        result = dict(probe(), ok=True, adjusted=changed, offset_before_s=offset,
                      source="sec_host_over_authenticated_ssh")
        state_path.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
        temp = state_path.with_suffix(".tmp")
        with temp.open("w") as stream:
            json.dump(result, stream)
        temp.chmod(0o644)
        temp.replace(state_path)
        return result

def main():
    try:
        if len(sys.argv) != 1:
            raise ValueError("arguments_not_allowed")
        raw = sys.stdin.buffer.read(4097)
        if len(raw) > 4096:
            raise ValueError("request_too_large")
        request = json.loads(raw)
        if not isinstance(request, dict):
            raise ValueError("object_required")
        if request.get("op") == "probe":
            result = dict(probe(), ok=True)
        elif request.get("op") == "apply":
            config = json.loads(CONFIG.read_text())
            result = apply(request, Path(config["remote_root"]))
        else:
            raise ValueError("operation_not_allowed")
        print(json.dumps(result), flush=True)
    except Exception as error:
        print(json.dumps(dict(ok=False, error=str(error)[:200])), flush=True)
        return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
