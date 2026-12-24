"""Occlusion helpers that combine masks with solved geometry."""

from __future__ import annotations

import cv2
import numpy as np

from studio.compositing.matte import MaskFiles
from studio.depth.align import sample, visible_points
from studio.reconstruction.alignment import fit_plane
from studio.storage.project import MaskLayer
from studio.tracking.solver import UNSOLVED, Solve


def _inside(mask: np.ndarray, uv: np.ndarray, info: dict, layer: MaskLayer) -> np.ndarray:
    # Shrink a little: features on the outline often belong to the background.
    k = max(3, mask.shape[1] // 240) | 1
    if layer.invert:
        mask = 255 - mask
    m = cv2.erode(mask, np.ones((k, k), np.uint8))
    return sample(m, uv, info["width"], info["height"]) > 128


def layer_points(solve: Solve, files: MaskFiles, layer: MaskLayer, info: dict, max_frames: int = 24) -> np.ndarray:
    """Indices of solved points that fall inside the mask in most frames where they are visible."""
    fr = [f for f in files.frames() if solve.frames[0] <= f <= solve.frames[-1]]
    if not fr:
        return np.zeros(0, int)
    fr = [fr[i] for i in np.unique(np.linspace(0, len(fr) - 1, max_frames).astype(int))]
    hit = np.zeros(len(solve.xyz), int)
    seen = np.zeros(len(solve.xyz), int)
    for f in fr:
        i = solve.index(f)
        m = files.read(f)
        if m is None or solve.status[i] == UNSOLVED:
            continue
        idx, uv, _ = visible_points(solve, i, info["width"], info["height"])
        seen[idx] += 1
        hit[idx[_inside(m, uv, info, layer)]] += 1
    return np.flatnonzero((hit >= 1) & (hit > 0.6 * seen))


def layer_distance(solve: Solve, idx: np.ndarray, layer: MaskLayer) -> dict | None:
    """Distance of a layer from the camera for every solve frame, in solver units.

    None means the solve has too few points on the object, so its depth order must be set by hand.
    """
    if layer.depth_mode == "manual" and layer.manual_distance > 0:
        return {"distance": np.full(len(solve.frames), layer.manual_distance), "points": 0, "source": "manual"}
    if layer.depth_mode == "front" or solve.meta["kind"] not in ("free", "zoom") or len(idx) < 5:
        return None
    p = solve.xyz[idx]
    z = np.einsum("nj,kj->nk", solve.r[:, 2], p) + solve.t[:, 2:3]
    d = np.median(z, axis=1)
    spread = float(np.median(np.percentile(z, 90, axis=1) - np.percentile(z, 10, axis=1)) / max(np.median(d), 1e-9))
    return {"distance": np.maximum(d, 1e-3), "points": len(idx), "source": "points", "spread": spread}


def make_occluder(solve: Solve, files: MaskFiles, layer: MaskLayer, info: dict, idx: np.ndarray) -> dict | None:
    """Fit a plane to the solved points of a masked object and cut it to the object's outline.

    Suits walls, doors, signs and other mostly flat things. Returns solver-space vertices and one face.
    """
    if len(idx) < 12 or solve.meta["kind"] not in ("free", "zoom"):
        return None
    p = solve.xyz[idx]
    fr = [f for f in files.frames() if solve.status[solve.index(f)] != UNSOLVED]
    if not fr:
        return None
    i_mid = solve.index(fr[len(fr) // 2])
    zmid = np.median(p @ solve.r[i_mid][2] + solve.t[i_mid][2])
    plane = fit_plane(p, 0.015 * zmid)
    if plane is None or plane[2].sum() < max(8, 0.5 * len(p)):
        return None
    n, d, inl = plane
    # Outline from the frame that shows most of the object without touching the image border.
    best, best_score = None, -1.0
    for f in [fr[i] for i in np.unique(np.linspace(0, len(fr) - 1, 16).astype(int))]:
        m = files.read(f)
        m = (m > 127).astype(np.uint8) if not layer.invert else (m <= 127).astype(np.uint8)
        area = m.mean()
        edge = (m[0].mean() + m[-1].mean()) / 2 + (m[:, 0].mean() + m[:, -1].mean()) / 2
        r = solve.r[solve.index(f)]
        facing = abs(r[2] @ n)
        if area > 0.001 and facing > 0.15 and area * facing * (1 - 0.8 * min(1, edge)) > best_score:
            best, best_score = (f, m), area * facing * (1 - 0.8 * min(1, edge))
    if best is None:
        return None
    f, m = best
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 0.004 * cv2.arcLength(c, True), True).reshape(-1, 2).astype(float)
    if len(c) < 3:
        return None
    i = solve.index(f)
    k = solve.intrinsics(i)
    uv = (c + 0.5) * [info["width"] / m.shape[1], info["height"] / m.shape[0]]
    ray = np.concatenate([k.undistort_normalized(k.pixel_to_normalized(uv)), np.ones((len(uv), 1))], 1) @ solve.r[i]
    o = solve.centers[i]
    den = ray @ n
    s = -(o @ n + d) / np.where(np.abs(den) < 1e-9, 1e-9, den)
    if (s <= 0).any() or (s > 20 * zmid).any():
        return None
    return {"vertices": o + ray * s[:, None], "frame": int(f), "points": int(inl.sum()),
            "residual": float(np.median(np.abs(p[inl] @ n + d)) / zmid), "normal": n}
