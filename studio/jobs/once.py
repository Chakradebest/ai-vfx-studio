"""One job for another program, such as the Blender add-on: VFX Studio --job <name> --project <folder> --params <json> --status <file>.

The status file gets one JSON object per line: progress, warning, result or error. A project that a window has open is never saved from here:
the jobs that can run then keep their results in folders of their own.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path

FREE = ("track_move", "cut_out", "export")  # these keep project.json as it is
SAVING = ("map_scene", "set_place")
OWN = ("track_video",)  # makes a project


def opened_by(folder: Path) -> bool:
    """Whether a window of the studio has this project open."""
    import psutil
    try:
        return psutil.pid_exists(int((folder / ".open").read_text()))
    except (OSError, ValueError):
        return False


def main(argv: list[str]) -> int:
    from studio.jobs.memory import give_back
    give_back()
    from studio.storage.files import app_home
    a = {k: argv[argv.index(k) + 1] for k in ("--job", "--project", "--params", "--status") if k in argv[:-1]}
    log = logging.getLogger("studio.worker")
    log.setLevel(logging.INFO)
    h = RotatingFileHandler(app_home() / "worker.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8", delay=True)
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    log.addHandler(h)
    from studio.jobs.worker import _plain
    with open(a["--status"], "a", encoding="utf-8", newline="\n") as out:
        def send(e: dict) -> None:
            out.write(json.dumps(e, default=_plain) + "\n")
            out.flush()

        send({"type": "progress", "stage": "Starting the studio", "fraction": 0.0, "message": ""})
        for fd in (1, 2):  # native libraries print, and a program without a console has nowhere to print to
            try:
                os.fstat(fd)
            except OSError:
                os.dup2(os.open(os.devnull, os.O_WRONLY), fd)
        try:
            from studio.core.errors import StudioError
            from studio.jobs.context import JobContext
            from studio.jobs.remote import JOBS as MORE
            from studio.jobs.services import JOBS
            from studio.motion.move import adopt_layers
            from studio.storage.project import Project
            job = a["--job"]
            if job not in (*FREE, *SAVING, *OWN):
                raise StudioError("not_allowed", "This job can only be started in the studio.")
            p = None
            if job not in OWN:
                p = Project.open(a["--project"])
                if job in SAVING and opened_by(p.root):
                    raise StudioError("in_use", "This project is open in VFX Studio.", "Close it there, or do this in the studio.")
                adopt_layers(p)
            ctx = JobContext(send)
            log.info("start %s for another program", a["--job"])
            r = (MORE.get(job) or JOBS[job])(p, json.loads(a.get("--params") or "{}"), ctx)
            log.info("done %s %s", a["--job"], ctx.timings)
            send({"type": "result", "result": r})
            return 0
        except StudioError as e:
            log.warning("failed %s: %s %s", a["--job"], e.code, e.details)
            send({"type": "error", **e.to_dict()})
        except Exception as e:
            log.error("crash %s\n%s", a["--job"], traceback.format_exc())
            send({"type": "error", "message": f"An unexpected error stopped the job: {e}", "hint": f"Details are in {app_home() / 'worker.log'}."})
    return 1


def remember_program() -> None:
    """Tell the Blender add-on where the studio is on this computer."""
    from studio.storage.files import app_home, write_json
    command = [sys.executable] if getattr(sys, "frozen", False) else [sys.executable, "-m", "studio"]
    write_json(app_home() / "studio.json", {"command": command})
