"""Worker process. Keeps native crashes and GPU memory away from the window.

Protocol: one JSON object per line. In: {"id", "job", "project", "params"}, {"cancel": id} or {"quit": true}.
Out: progress, warning, log, result, error and cancelled events carrying the job id.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
import traceback
from logging.handlers import RotatingFileHandler
from queue import Queue

from studio.ai.models import drop_old_files
from studio.core.errors import Cancelled, StudioError
from studio.jobs.memory import give_back
from studio.storage.files import app_home


def main() -> int:
    give_back()
    # Native libraries print to stdout. Keep the real one for the protocol and point fd 1 at stderr.
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n", buffering=1)
    os.dup2(2, 1)
    # Move the command pipe away from stdin, so child programs do not inherit it.
    pipe = os.dup(0)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    lock = threading.Lock()
    log = logging.getLogger("studio.worker")
    log.setLevel(logging.INFO)
    h = RotatingFileHandler(app_home() / "worker.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(h)
    try:
        if freed := drop_old_files():
            log.info("removed AI files of older versions: %.0f MB", freed / 1e6)
    except OSError as e:
        log.warning("files of older versions could not be removed: %s", e)

    def send(obj: dict) -> None:
        with lock:
            proto.write(json.dumps(obj, default=_plain) + "\n")
            proto.flush()

    q: Queue = Queue()
    cancels: dict[str, threading.Event] = {}

    def read() -> None:
        for line in _lines(pipe):
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if "cancel" in m:
                cancels.setdefault(m["cancel"], threading.Event()).set()
            elif m.get("quit"):
                break
            else:
                cancels.setdefault(m["id"], threading.Event())
                q.put(m)
        for c in cancels.values():
            c.set()
        q.put(None)

    threading.Thread(target=read, daemon=True).start()
    send({"type": "ready", "pid": os.getpid()})
    from studio.jobs.context import JobContext
    from studio.jobs.services import JOBS
    from studio.storage.project import Project
    while (m := q.get()) is not None:
        jid = m["id"]
        ctx = JobContext(lambda e, jid=jid: send({"id": jid, **e}), cancels[jid])
        log.info("start %s", m["job"])
        try:
            p = Project.open(m["project"]) if m.get("project") else None
            r = JOBS[m["job"]](p, m.get("params") or {}, ctx)
            send({"id": jid, "type": "result", "result": r, "timings": ctx.timings, "warnings": ctx.warnings})
            log.info("done %s %s", m["job"], ctx.timings)
        except Cancelled:
            send({"id": jid, "type": "cancelled"})
            log.info("cancelled %s", m["job"])
        except StudioError as e:
            send({"id": jid, "type": "error", **e.to_dict()})
            log.warning("failed %s: %s %s", m["job"], e.code, e.details)
        except Exception as e:
            log.error("crash %s\n%s", m["job"], traceback.format_exc())
            oom = "out of memory" in str(e).lower() or isinstance(e, MemoryError)
            send({"id": jid, "type": "error", "code": "out_of_memory" if oom else "internal",
                  "message": "The GPU or system memory ran out." if oom else f"An unexpected error stopped the job: {e}",
                  "hint": "Close other GPU programs or choose a lower quality preset." if oom else
                  f"Details are in {app_home() / 'worker.log'}.", "details": {"trace": traceback.format_exc()[-1500:]}})
        finally:
            cancels.pop(jid, None)
            give_back()
    return 0


def _lines(fd: int):
    """Lines from the command pipe.

    On Windows a pending read locks the pipe: any library or child that merely asks what kind of handle it is then waits
    forever. That happens while DLLs load in programs without a console. So look first, and read only what is there.
    """
    waiting = None
    if sys.platform == "win32":
        import ctypes
        import msvcrt
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.PeekNamedPipe.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        handle, n = msvcrt.get_osfhandle(fd), ctypes.c_ulong()

        def waiting() -> int:
            """Bytes that can be read now, or -1 when the other side is gone."""
            return n.value if k.PeekNamedPipe(handle, None, 0, None, ctypes.byref(n), None) else -1
    buf = b""
    while True:
        size = 65536
        if waiting:
            size = waiting()
            if size == 0:
                time.sleep(0.02)
                continue
        data = os.read(fd, size) if size > 0 else b""
        if not data:
            return
        *lines, buf = (buf + data).split(b"\n")
        yield from (x.decode("utf-8") for x in lines)


def _plain(o):
    import numpy as np
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


if __name__ == "__main__":
    sys.exit(main())
