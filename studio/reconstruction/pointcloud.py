"""Point cloud color sampling and PLY export."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from studio.media.scrub import FrameServer
from studio.storage.files import write_atomic
from studio.tracking.solver import KEYFRAME, Solve


def color_points(solve: Solve, info: dict, pts: np.ndarray, samples: int = 8) -> None:
    """Give every point the median color it has in a few keyframes, and store it in the solve."""
    keys = np.flatnonzero(solve.status == KEYFRAME)
    if not len(keys) or not len(solve.xyz):
        return
    srv = FrameServer(info, pts, 960, 64)
    vals = np.full((samples, len(solve.xyz), 3), np.nan, np.float32)
    try:
        for s, i in enumerate(keys[np.linspace(0, len(keys) - 1, min(samples, len(keys))).astype(int)]):
            img = srv.get(int(solve.frames[i]))
            uv, z = solve.project(int(i))
            uv = uv * [img.shape[1] / info["width"], img.shape[0] / info["height"]]
            ok = (z > 0) & np.isfinite(uv).all(1)
            ok &= (np.nan_to_num(uv) >= 0).all(1) & (np.nan_to_num(uv) < [img.shape[1], img.shape[0]]).all(1)
            p = uv[ok].astype(int)
            vals[s, ok] = img[p[:, 1], p[:, 0]]
    finally:
        srv.close()
    seen = np.isfinite(vals[..., 0]).any(0)
    rgb = np.full((len(solve.xyz), 3), 160, np.uint8)
    rgb[seen] = np.nanmedian(vals[:, seen], axis=0).astype(np.uint8)
    solve.rgb = rgb
    f = solve.folder / "points.npz"
    with np.load(f) as z:
        data = {k: z[k] for k in z.files}
    data["rgb"] = rgb
    np.savez(solve.folder / "points.tmp.npz", **data)
    (solve.folder / "points.tmp.npz").replace(f)


def write_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray, conf: np.ndarray, err: np.ndarray) -> None:
    rec = np.empty(len(xyz), dtype=[("p", "<f4", 3), ("c", "u1", 3), ("conf", "<f4"), ("err", "<f4")])
    rec["p"], rec["c"], rec["conf"], rec["err"] = xyz, rgb, conf, err
    head = ("ply\nformat binary_little_endian 1.0\n" f"element vertex {len(xyz)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            "property float confidence\nproperty float reprojection_error\nend_header\n")
    write_atomic(path, head.encode() + rec.tobytes())
