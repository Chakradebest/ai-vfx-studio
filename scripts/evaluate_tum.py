"""Measure tracking on real footage from the TUM RGB-D benchmark, whose camera path was recorded by a motion capture system.

uv run python scripts/evaluate_tum.py <extracted sequence folder> [--start 0] [--count 300] [--focal]

Download a sequence from https://cvg.cit.tum.de/data/datasets/rgbd-dataset (CC BY 4.0). Only rgb/, rgb.txt and groundtruth.txt are used.
The studio gets the images alone, with default settings; --focal also gives it the published focal length.
"""

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
FOCAL = {"freiburg1": 517.3, "freiburg2": 520.9, "freiburg3": 535.4}


def read(path: Path) -> list[list[str]]:
    return [ln.split() for ln in path.read_text().splitlines() if ln and ln[0] != "#"]


def main() -> None:
    from studio.core.transforms import umeyama
    from studio.jobs.context import JobContext
    from studio.jobs.services import JOBS, apply_result
    from studio.storage.project import Project
    from studio.tracking.solver import Solve
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("--start", type=int, default=0)
    a.add_argument("--count", type=int, default=300)
    a.add_argument("--focal", action="store_true")
    a.add_argument("--device", default="auto")
    a.add_argument("--keep", type=Path)
    a.add_argument("--set", type=json.loads, default={}, help="solver settings as JSON, for experiments")
    a = a.parse_args()
    truth_f = next(v for k, v in FOCAL.items() if k in a.folder.name)
    rows = read(a.folder / "rgb.txt")[a.start:a.start + a.count]
    gt = np.array(read(a.folder / "groundtruth.txt"), float)
    tmp = a.keep or Path(tempfile.mkdtemp())
    (tmp / "img").mkdir(parents=True, exist_ok=True)
    for i, (_, f) in enumerate(rows):
        shutil.copyfile(a.folder / f, tmp / "img" / f"f_{i:05d}.png")
    p = Project.create(tmp, "tum")
    ctx = JobContext(lambda e: sys.stderr.write(json.dumps(e) + "\n") if e.get("type") == "log" else None)
    apply_result(p, JOBS["import_media"](p, {"path": str(tmp / "img"), "sequence_fps": 30}, ctx))
    p.data["tracking"]["device"] = a.device
    t0 = time.time()
    r = JOBS["solve"](p, {"solve": {**({"focal_mode": "fixed", "focal_px": truth_f} if a.focal else {}), **a.set}}, ctx)
    seconds = time.time() - t0
    apply_result(p, r)
    s = Solve(p.solve_dir(p.data["active_solve"]))
    from studio.tracking.solver import UNSOLVED
    ok = np.flatnonzero(s.status != UNSOLVED)
    t = np.array([float(x[0]) for x in rows])
    out = {"sequence": a.folder.name.removeprefix("rgbd_dataset_"), "frames": f"{a.start}-{a.start + len(rows) - 1}", "kind": r["solve"]["kind"],
           "rating": r["solve"].get("rating"), "solved": round(len(ok) / len(rows), 3), "focal_px": round(float(np.median(s.focal)), 1),
           "focal_error_pct": round(100 * (float(np.median(s.focal)) / truth_f - 1), 2), "seconds": round(seconds, 1),
           "rms_px": s.meta["metrics"]["rms_px"], "warnings": [w["code"] for w in ctx.warnings]}
    ok = ok[(t[ok] >= gt[0, 0]) & (t[ok] <= gt[-1, 0])]
    if r["solve"]["kind"] in ("free", "zoom") and len(ok) > 10:
        g = np.stack([np.interp(t[ok], gt[:, 0], gt[:, k]) for k in (1, 2, 3)], 1)
        gr = Slerp(gt[:, 0], Rotation.from_quat(gt[:, 4:8]))(t[ok]).as_matrix()  # camera to world
        k, q, m = umeyama(s.centers[ok], g)
        e = np.linalg.norm(k * s.centers[ok] @ q.T + m - g, axis=1)
        dr = Rotation.from_matrix(np.einsum("ij,njk,nkl->nil", q, s.r[ok].transpose(0, 2, 1), gr.transpose(0, 2, 1)))
        dr = np.degrees((dr.mean().inv() * dr).magnitude())
        path = np.linalg.norm(np.diff(g, axis=0), axis=1).sum()
        out.update(path_m=round(float(path), 2), rmse_mm=round(1000 * float(np.sqrt((e**2).mean())), 1), worst_mm=round(1000 * float(e.max()), 1),
                   rmse_pct_of_path=round(100 * float(np.sqrt((e**2).mean())) / path, 2), rotation_rms_deg=round(float(np.sqrt((dr**2).mean())), 2))
    sys.stdout.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
