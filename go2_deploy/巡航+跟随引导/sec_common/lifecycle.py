"""Small, explicit ownership of existing service threads; no scheduler or retries."""

import threading
import time


class WorkerGroup:
    """Start named workers once; signal their existing event and join boundedly.

    Closing never sends a robot command. Workers retain their original polling and
    I/O timeouts. A returned thread name means shutdown is still pending, not done.
    A closed instance cannot be restarted; construct a fresh service instead.
    """

    def __init__(self, stop_event, workers):
        self.stop_event = stop_event
        self.workers = tuple(workers)
        self._lock = threading.RLock()
        self._threads = []
        self._started = False

    def start(self):
        with self._lock:
            if self.stop_event.is_set():
                raise RuntimeError("Cannot start a closed service")
            if self._started:
                return
            try:
                for name, target in self.workers:
                    thread = threading.Thread(target=target, name=name, daemon=True)
                    thread.start()
                    self._threads.append(thread)
                self._started = True
            except BaseException:
                self.stop_event.set()
                raise

    def close(self, timeout=3.0):
        # Synchronize with start so no worker can be launched after close returns.
        with self._lock:
            self.stop_event.set()
            threads = tuple(self._threads)
        deadline = time.monotonic() + max(0.0, timeout)
        current = threading.current_thread()
        for thread in threads:
            if thread is not current:
                thread.join(max(0.0, deadline - time.monotonic()))
        return tuple(thread.name for thread in threads if thread.is_alive())
