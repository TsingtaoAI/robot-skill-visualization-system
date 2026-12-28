"""Startup clock alignment over existing authenticated SSH; no navigation commands."""
from contextlib import contextmanager
import threading
import json
import math
from pathlib import Path
import shlex
import time

HELPER = "/usr/local/lib/sec-clock/helper.py"
REVISION = "lan_clock_v1"
ACTIVE = {"starting", "mapping", "stopping", "saving", "localizing", "awaiting_confirmation", "resuming"}
PROBE = "import json,time;from pathlib import Path;print(json.dumps(dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),monotonic=time.monotonic(),wall_time=time.time(),installed=Path('/usr/local/lib/sec-clock/helper.py').is_file())))"


def select_sample(samples, max_rtt=.5):
    good = [s for s in samples if 0 <= s["rtt_s"] <= max_rtt
            and abs(s["wall_elapsed_s"] - s["rtt_s"]) <= .05
            and 1704067200 <= s["reference_unix"] <= 4102444800]
    if not good:
        raise ValueError("时钟采样延迟过大或电脑时间发生变化，稍后重试")
    if len({s["boot_id"] for s in good}) != 1:
        raise ValueError("采样过程中 Go2 重启，稍后重试")
    anchors = [s["reference_unix"] - s["monotonic"] for s in good]
    if max(anchors) - min(anchors) > .5:
        raise ValueError("采样期间参考时钟变化，稍后重试")
    return min(good, key=lambda s: s["rtt_s"])


class ClockSync:
    def __init__(self, robot):
        self.r = robot
        self.enabled = robot.config.get("clock_sync", {}).get("enabled", False)
        self.synchronizing = False
        self._transaction = threading.Lock()
        self.verified_boot = None
        self.summary = dict(state="waiting" if self.enabled else "disabled",
                            message="等待检查局域网时钟" if self.enabled else "自动校时未开启")

    def status(self):
        return dict(self.summary, enabled=self.enabled, synchronizing=self.synchronizing)

    def publish(self, state, message, **values):
        self.summary = dict(state=state, message=message, checked_at=time.time(), **values)

    def sample(self):
        m0, t0 = time.monotonic(), time.time()
        value = json.loads(self.r.python(PROBE, timeout=5))
        t1, m1 = time.time(), time.monotonic()
        for key in ("monotonic", "wall_time"):
            if type(value.get(key)) not in (int, float) or not math.isfinite(value[key]):
                raise ValueError("机器狗返回了无效的时钟数据")
        return dict(value, rtt_s=m1-m0, wall_elapsed_s=t1-t0,
                    reference_unix=t0+(m1-m0)/2,
                    offset_s=t0+(m1-m0)/2-value["wall_time"])

    @contextmanager
    def startup(self, operation):
        # Own the whole check -> launch transaction, not only clock_settime.
        with self._transaction:
            if self.enabled:
                try:
                    self._check_once(operation)
                except Exception as exc:
                    self.publish("retrying", "启动前校时失败，请重试", detail=str(exc)[-200:])
                    raise ValueError("启动前校时失败：" + str(exc)) from exc
                if self.summary["state"] != "synced":
                    raise ValueError(self.summary["message"] + "；本次任务尚未启动")
            yield self.verified_boot if self.enabled else None

    def check_once(self):
        with self._transaction:
            self._check_once()

    def _check_once(self, startup_operation=None):
        first = select_sample([self.sample()])
        on_boot = getattr(self.r, "observe_boot", None)
        if on_boot is not None:
            on_boot(first["boot_id"])
        if not first.get("installed"):
            self.publish("needs_install", "首次校时需要安装 Go2 校时工具", offset_s=first["offset_s"])
            return
        if self.verified_boot == first["boot_id"] and abs(first["offset_s"]) <= .5:
            self.publish("synced", "局域网时钟已对齐", offset_s=first["offset_s"], rtt_s=first["rtt_s"], boot_id=first["boot_id"])
            return
        with self.r.lock:
            if (self.r.navigation.active()
                    or getattr(self.r, "auxiliary_mapping_active", lambda: False)()
                    or (self.r.current or {}).get("phase") in ACTIVE
                    or ((self.r.operation or {}).get("state") == "running"
                        and not (startup_operation is not None and self.r.operation is startup_operation))):
                self.publish("waiting_idle", "待结束定位／建图后自动校时", offset_s=first["offset_s"])
                return
            self.synchronizing = True
        try:
            sample = select_sample([first, self.sample(), self.sample()])
            payload = dict(op="apply", boot_id=sample["boot_id"],
                           reference_monotonic=sample["monotonic"], reference_unix=sample["reference_unix"])
            # Fixed privileged executable and data-only stdin; never execute supplied text.
            command = "printf %s " + shlex.quote(json.dumps(payload)) + " | sudo -n /usr/bin/python3 -I " + HELPER
            result = json.loads(self.r.ssh(command, timeout=5))
            if not result.get("ok") or result.get("revision") != REVISION:
                raise ValueError("Go2 校时工具未完成校准")
            after = select_sample([self.sample(), self.sample(), self.sample()])
            if after["boot_id"] != sample["boot_id"] or abs(after["offset_s"]) > .25:
                raise ValueError("校时后误差仍超出 0.25 秒，等待下一轮复核")
            self.verified_boot = after["boot_id"]
            self.publish("synced", "已自动按 SEC 电脑时间校准", offset_s=after["offset_s"],
                         rtt_s=after["rtt_s"], adjusted=result.get("adjusted"),
                         offset_before_s=result.get("offset_before_s"), boot_id=after["boot_id"])
            path = self.r.store.root / "clock_sync_last.json"
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(self.summary, ensure_ascii=False))
            temp.replace(path)
        finally:
            with self.r.lock:
                self.synchronizing = False

    def run(self):
        if not self.enabled:
            return
        while not self.r.shutdown.is_set():
            try:
                self.check_once()
            except Exception as error:
                self.publish("retrying", "局域网校时暂未完成，将自动重试", detail=str(error)[-200:])
            self.r.shutdown.wait(30)
