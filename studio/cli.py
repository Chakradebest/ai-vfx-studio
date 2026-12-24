"""Command line access to the same pipeline as the desktop application."""

from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path

from studio.core.errors import Cancelled, StudioError
from studio.jobs.context import JobContext
from studio.jobs.services import JOBS, apply_result
from studio.storage.project import Project


def _ctx() -> JobContext:
    def show(e: dict) -> None:
        if e["type"] == "progress":
            f = e["fraction"]
            print(f"\r{e['stage']}: {'' if f is None else f'{100 * f:3.0f}% '}{e['message']:<40}", end="", file=sys.stderr, flush=True)
        else:
            print(f"\n{e['type']}: {e.get('message')} {e.get('hint', '')}", file=sys.stderr)
    c = JobContext(show)
    signal.signal(signal.SIGINT, lambda *_: c.cancel_event.set())
    return c


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vfx-studio-cli", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("new", help="create a project from footage")
    n.add_argument("footage"), n.add_argument("--folder", default="."), n.add_argument("--name"), n.add_argument("--fps", type=float, default=24)
    r = sub.add_parser("run", help="run one job on a project")
    r.add_argument("project"), r.add_argument("job", choices=sorted(JOBS)), r.add_argument("--params", default="{}", help="JSON")
    r.add_argument("--range", nargs=2, type=int), r.add_argument("--preset", choices=["preview", "balanced", "high"])
    m = sub.add_parser("models", help="list or download AI models")
    m.add_argument("--download")
    sub.add_parser("info", help="show hardware and software")
    a = ap.parse_args(argv)
    ctx = _ctx()
    try:
        if a.cmd == "info":
            from studio.diagnostics.report import environment
            print(json.dumps(environment(), indent=1))
        elif a.cmd == "models":
            from studio.gpu.models import MODELS, is_installed
            if a.download:
                JOBS["download_model"](None, {"model": a.download}, ctx)
            for x in MODELS.values():
                print(f"{x.id:26} {x.size / 1e6:5.0f} MB  {x.license:11} {'installed' if is_installed(x.id) else 'not installed'}")
        elif a.cmd == "new":
            p = Project.create(Path(a.folder), a.name or Path(a.footage).stem)
            apply_result(p, JOBS["import_media"](p, {"path": str(Path(a.footage).resolve()), "sequence_fps": a.fps}, ctx))
            print(p.root)
        else:
            p = Project.open(Path(a.project))
            if a.range:
                p.data["range"] = a.range
            if a.preset:
                p.data["tracking"] = {"preset": a.preset}
            p.save()
            res = JOBS[a.job](p, json.loads(a.params), ctx)
            apply_result(p, res)
            print(json.dumps({"result": res, "timings": ctx.timings}, indent=1, default=str))
    except StudioError as e:
        print(f"\n{e.message} {e.hint}", file=sys.stderr)
        return 1
    except Cancelled:
        print("\nCancelled. Finished work is kept and continues next time.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
