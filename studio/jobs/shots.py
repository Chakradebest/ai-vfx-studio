"""Videos with cuts. Every shot has a camera of its own, so every shot is a project of its own: the first one is the project itself,
the others lie in its folder ``shots``. They share the footage and nothing else, so what is added to one stays out of the others.
"""

from __future__ import annotations

import shutil
from copy import deepcopy
from pathlib import Path

from studio.core.errors import StudioError
from studio.jobs.context import JobContext
from studio.storage.project import DEFAULTS, Project

SHORT = 12  # frames; less is a flash, not a shot


def main_of(p: Project) -> Project:
    """The project a shot belongs to, or the project itself."""
    up = p.root.parent.parent
    return Project.open(up) if p.data.get("shot") and p.root.parent.name == "shots" and (up / "project.json").exists() else p


def all_of(p: Project) -> list[Path]:
    """Folders of all shots, in the order of the video."""
    m = main_of(p)
    found = [m.root, *(d.parent for d in m.path("shots").glob("*.vfxproj/project.json"))]
    return sorted(found, key=lambda d: Project.open(d).frame_range[0])


def cuts_of(p: Project) -> list[tuple[int, int]]:
    """First and last frame of every shot, from the last tracking of the whole range."""
    from studio.tracking.store import TrackStore
    key = p.data.get("tracks")
    if not key or not TrackStore.exists(p.path("cache", "track", key)):
        return []
    t = TrackStore(p.path("cache", "track", key))
    ends = [int(t.frames[a]) for a, _ in t.segments()] + [int(t.frames[-1]) + int(t.meta["step"])]
    return [(a, b - 1) for a, b in zip(ends[:-1], ends[1:]) if b - a >= SHORT]


def split(p: Project) -> list[Project]:
    """A project for every other shot. The own range becomes the longest shot, which is the one that was solved."""
    if p.data.get("shot"):
        raise StudioError("is_shot", "This is one shot of a longer video already.")
    parts = cuts_of(p)
    if len(parts) < 2:
        raise StudioError("one_shot", "No cuts were found in this video.", "It is one shot, so there is nothing to split.")
    own = max(parts, key=lambda s: s[1] - s[0])
    out = []
    for n, (a, b) in enumerate(parts, 1):
        if (a, b) == own:
            p.data["range"], p.data["shot"] = [a, b], None
            continue
        d = p.path("shots", f"Shot {n}.vfxproj")
        if (d / "project.json").exists():
            q = Project.open(d)
            if list(q.frame_range) == [a, b]:
                out.append(q)
                continue
            shutil.rmtree(d)
        p.path("shots").mkdir(exist_ok=True)
        q = Project.create(p.path("shots"), f"Shot {n}")
        shutil.copytree(p.path("media"), q.path("media"), dirs_exist_ok=True)
        q.data.update(deepcopy({k: DEFAULTS[k] for k in ("solves", "layers")}))
        q.data.update(name=f"{p.name}, shot {n}", shot=n, range=[a, b], tracking=deepcopy(p.data["tracking"]), camera=deepcopy(p.data["camera"]), media=deepcopy(p.media))
        q.data["media"]["path"] = str(p.media_path())
        q.data["media"]["relative"] = q.data["media"]["copied"] = None
        q.save()
        out.append(q)
    return out


def track_shots(p: Project, q: dict, ctx: JobContext) -> dict:
    """Split at the cuts and match the camera of every shot."""
    from studio.jobs.services import apply_result, auto
    made = split(p)
    done, bad = [], []
    for n, s in enumerate(made, 1):
        if not s.data["active_solve"]:
            sub = JobContext(lambda e, n=n: ctx._emit({**e, "stage": f"Shot {n} of {len(made)}: {e['stage']}"} if e.get("type") == "progress" else e), ctx.cancel_event)
            try:
                apply_result(s, auto(s, {"depth": q.get("depth", True)}, sub))
            except StudioError as e:
                bad.append(f"{s.name}: {e.message}")
                continue
        done.append(str(s.root))
    for t in bad:
        ctx.warn("shot_failed", t, "The other shots are ready.")
    return {"shots": {"ready": done, "failed": bad, "range": p.data["range"]}}
