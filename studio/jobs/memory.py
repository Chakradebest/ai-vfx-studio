"""Gives memory back to Linux.

Its C library keeps freed blocks for later, per thread. With many threads and large pictures one process grew to 9 GB, though
less than 2 GB were in use. Windows and macOS give memory back by themselves.
"""

from __future__ import annotations

import ctypes
import gc
import sys

_libc = None


def give_back() -> None:
    """Call it when a process starts and after every job."""
    global _libc
    if not sys.platform.startswith("linux"):
        return
    if _libc is None:
        _libc = ctypes.CDLL(None)
        if not hasattr(_libc, "malloc_trim"):  # not glibc
            _libc = False
        if _libc:
            _libc.mallopt(-8, 4)  # M_ARENA_MAX: a few pools instead of eight for every core
            _libc.mallopt(-3, 1 << 20)  # M_MMAP_THRESHOLD: pictures get blocks of their own, which go back at once
    if _libc:
        gc.collect()
        _libc.malloc_trim(0)
