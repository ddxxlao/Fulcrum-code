from __future__ import annotations

import contextlib
import threading
import time


class QueueWaitExpired(RuntimeError):
    pass


class QueueCancelled(RuntimeError):
    pass


class Admission:
    def __init__(self, status_lock):
        self._changed = threading.Condition(status_lock)
        self.reserved = 0
        self.rejected = 0
        self.draining = False

    def reserve(self, limit: int | None) -> bool | None:
        with self._changed:
            if self.draining:
                return None
            if limit is not None and self.reserved >= limit:
                self.rejected += 1
                return False
            self.reserved += 1
            return True

    def release(self) -> None:
        with self._changed:
            if not self.reserved:
                raise RuntimeError("no inference reservation to release")
            self.reserved -= 1
            if not self.reserved:
                self._changed.notify_all()

    def begin_drain(self) -> int:
        with self._changed:
            self.draining = True
            return self.reserved

    def wait_for_drain(self, timeout: float) -> int:
        with self._changed:
            self._changed.wait_for(lambda: not self.reserved, timeout)
            return self.reserved


def _check_wait(deadline: float | None, cancel: threading.Event, interval: float) -> float:
    if cancel.is_set():
        raise QueueCancelled("the client disconnected while waiting for the engine")
    if deadline is None:
        return interval
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise QueueWaitExpired("the inference queue wait deadline expired; retry later")
    return min(interval, remaining)


def try_acquire(fifo, deadline: float | None, cancel: threading.Event, interval: float) -> bool:
    if not fifo.acquire(timeout=_check_wait(deadline, cancel, interval)):
        return False
    try:
        _check_wait(deadline, cancel, interval)
    except (QueueWaitExpired, QueueCancelled):
        fifo.release()
        raise
    return True


@contextlib.contextmanager
def inference_turn(fifo, deadline: float | None, cancel: threading.Event):
    while not try_acquire(fifo, deadline, cancel, 0.1):
        pass
    try:
        yield
    finally:
        fifo.release()
