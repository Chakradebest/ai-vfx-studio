"""Synthetic clips with known cameras, rendered once and kept in tests/_out (not in the repository)."""

import json
import os
import uuid
from pathlib import Path

import numpy as np

from studio.core.transforms import rotation_angle_deg, umeyama
from studio.diagnostics.synthetic import Scene, make_scene, write_video
from studio.jobs.context import JobContext
from studio.media.probe import apply_index, build_index, probe
from studio.tracking.pipeline import TrackSettings, run_tracking
from studio.tracking.solver import Solve, SolveSettings, solve
from studio.tracking.store import TrackStore

OUT = Path(__file__).resolve().parents[1] / "_out"


def clip(kind="walk", n=60, focal=820.0, **kw) -> tuple[Path, Scene]:
    name = "_".join(str(x) for x in (kind, n, focal, *[f"{k}{v}" for k, v in sorted(kw.items())])) + ".mp4"
    sc = make_scene(kind, n, focal=focal, **kw)
    p = OUT / name
    if not p.exists():
        OUT.mkdir(exist_ok=True)
        tmp = OUT / f"{uuid.uuid4().hex}.mp4"
        write_video(sc, tmp, workers=4)
        os.replace(tmp, p)
    return p, sc


def media(path):
    i = probe(path)
    ix = build_index(i)
    return apply_index(i, ix), ix["pts"]


def run(tmp_path, kind="walk", n=60, focal=820.0, settings=None, track=None, mask_fn=None, **kw):
    """Track and solve a clip. Returns (solve, scene, metadata, context)."""
    p, sc = clip(kind, n, focal, **kw)
    info, pts = media(p)
    ctx = JobContext()
    run_tracking(info, pts, 0, n - 1, track or TrackSettings(device="cpu"), tmp_path / "tracks", ctx, mask_fn)
    meta = solve(TrackStore(tmp_path / "tracks"), info, pts, 0, n - 1, settings or SolveSettings(), tmp_path / "s1", ctx)
    return Solve(tmp_path / "s1"), sc, meta, ctx


def errors(s: Solve, sc: Scene) -> dict:
    """Pose errors after the best similarity alignment, which monocular solving can never fix by itself."""
    gc = -np.einsum("nji,nj->ni", sc.r_wc, sc.t_wc)
    path = np.linalg.norm(np.diff(gc, axis=0), axis=1).sum()
    out = {"focal": abs(s.focal[len(s.focal) // 2] / sc.intrinsics(len(s.focal) // 2).fx - 1)}
    m = len(gc) // 2
    out["rotation_deg"] = float(rotation_angle_deg(s.r @ s.r[m].T, sc.r_wc @ sc.r_wc[m].T).max())
    if path > 0:
        k, r, t = umeyama(s.centers, gc)
        out["position"] = float(np.linalg.norm(k * s.centers @ r.T + t - gc, axis=1).max() / path)
    log = OUT / "accuracy.jsonl"
    with open(log, "a") as f:
        f.write(json.dumps({"test": os.environ.get("PYTEST_CURRENT_TEST", ""), **out, "rms_px": s.meta["metrics"]["rms_px"]}) + "\n")
    return out
