"""What a running job may use to report progress, time stages and notice cancellation."""

from __future__ import annotations

import contextlib
import threading
import time
from collections.abc import Callable

from studio.core.errors import Cancelled


class JobContext:
    def __init__(self, emit: Callable[[dict], None] | None = None, cancel: threading.Event | None = None):
        self._emit = emit or (lambda e: None)
        self.cancel_event = cancel or threading.Event()
        self.timings: dict[str, float] = {}
        self.warnings: list[dict] = []
        self._last = 0.0
        self._stage = ""

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def check(self) -> None:
        if self.cancelled:
            raise Cancelled

    def progress(self, fraction: float | None, message: str = "", force: bool = False, **extra) -> None:
        """fraction is measured work done in the current stage, or None when the amount is unknown."""
        now = time.perf_counter()
        if force or now - self._last > 0.1 or fraction == 1:
            self._last = now
            self._emit({"type": "progress", "stage": self._stage, "fraction": fraction, "message": message, **extra})

    def warn(self, code: str, message: str, hint: str = "") -> None:
        w = {"code": code, "message": message, "hint": hint}
        if w not in self.warnings:
            self.warnings.append(w)
            self._emit({"type": "warning", **w})

    def log(self, message: str) -> None:
        self._emit({"type": "log", "message": message})

    @contextlib.contextmanager
    def stage(self, name: str):
        self.check()
        self._stage = name
        self.progress(0.0, "", force=True)
        t = time.perf_counter()
        try:
            yield
        finally:
            self.timings[name] = round(self.timings.get(name, 0) + time.perf_counter() - t, 3)
