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


def on_surface(solve: Solve, files: MaskFiles, layer: MaskLayer, info: dict, vertices: np.ndarray, max_frames: int = 12) -> np.ndarray:
    """For every vertex of the reconstructed scene, in solver units, whether the mask covers it."""
    fr = [f for f in files.frames() if solve.frames[0] <= f <= solve.frames[-1] and solve.status[solve.index(f)] != UNSOLVED]
    hit, seen = np.zeros(len(vertices), int), np.zeros(len(vertices), int)
    for f in [fr[i] for i in np.unique(np.linspace(0, len(fr) - 1, max_frames).astype(int))] if fr else []:
        m = files.read(f)
        if m is None or not (m > 127).any():
            continue
        i = solve.index(f)
        c = vertices @ solve.r[i].T + solve.t[i]
        uv = np.nan_to_num(solve.intrinsics(i).project_camera(c), nan=-1.0)
        j = np.flatnonzero((c[:, 2] > 0) & (uv >= 0).all(1) & (uv[:, 0] < info["width"]) & (uv[:, 1] < info["height"]))
        near = np.full((90, 160), 1e30, np.float32)  # a coarse picture of the nearest distances says what is hidden
        q = (uv[j] / [info["width"], info["height"]] * [160, 90]).astype(int)
        np.minimum.at(near, (q[:, 1], q[:, 0]), c[j, 2].astype(np.float32))
        near = cv2.erode(near, np.ones((5, 5), np.uint8))  # the smallest of the neighbourhood, so nothing shows through between points
        j = j[c[j, 2] < 1.05 * near[q[:, 1], q[:, 0]]]
        seen[j] += 1
        hit[j[_inside(m, uv[j], info, layer)]] += 1
    return (hit >= 1) & (hit > 0.6 * seen)


def surface_points(solve: Solve, files: MaskFiles, layer: MaskLayer, info: dict, vertices: np.ndarray) -> np.ndarray:
    """Points of the reconstructed scene, in solver units, that a mask covers. For objects with too few tracked points of their own."""
    return vertices[on_surface(solve, files, layer, info, vertices)]


def distance_map(points: np.ndarray, r: np.ndarray, t: np.ndarray, k, spacing: float, size: tuple[int, int]) -> np.ndarray | None:
    """How far away an object is at every pixel, seen without lens distortion. None when it is not in the picture.

    A building is much nearer at one corner than at the other, so one distance for all of it sorts objects beside it wrongly.
    points lie on its surface, about spacing apart. Between and around them the distance is filled smoothly.
    """
    w, h = size
    c = points @ r.T + t
    c = c[c[:, 2] > 1e-6]
    x, y = (k.fx * c[:, 0] / c[:, 2] + k.cx) * w / k.width, (k.fy * c[:, 1] / c[:, 2] + k.cy) * h / k.height
    on = (x >= 0) & (y >= 0) & (x < w) & (y < h)
    if on.sum() < 5:
        return None
    x, y, z = x[on].astype(int), y[on].astype(int), c[on, 2].astype(np.float32)
    nearest = np.full((h, w), 1e30, np.float32)
    np.minimum.at(nearest, (y, x), z)
    # The far side of the object shows through between the points of the near side. It is dropped.
    gap = spacing * k.fx / k.width * w / float(np.percentile(z, 10))
    n = 2 * int(np.clip(np.ceil(gap), 1, 20)) + 1
    front = cv2.erode(nearest, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))
    known = (nearest < 1e29) & (nearest < 1.04 * front + spacing)
    inv = np.where(known, 1 / nearest, 0).astype(np.float32)
    weight = known.astype(np.float32)
    levels = [(inv, weight)]
    while min(levels[-1][0].shape) > 2:
        a, b = levels[-1]
        to = ((a.shape[1] + 1) // 2, (a.shape[0] + 1) // 2)
        levels.append((cv2.resize(a, to, interpolation=cv2.INTER_AREA), cv2.resize(b, to, interpolation=cv2.INTER_AREA)))
    a, b = levels.pop()
    out = np.full(a.shape, a.sum() / max(b.sum(), 1e-9), np.float32)
    out = np.where(b > 0, a / np.maximum(b, 1e-9), out)
    for a, b in reversed(levels):
        up = cv2.resize(out, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR)
        s = np.minimum(1, b * 4)
        out = up * (1 - s) + a / np.maximum(b, 1e-9) * s
    return 1 / np.maximum(out, 1e-9)


def layer_distance(solve: Solve, idx: np.ndarray, layer: MaskLayer, surface: np.ndarray | None = None) -> dict | None:
    """Distance of a layer from the camera for every solve frame, in solver units.

    surface are points of the reconstructed scene, used when the object has too few tracked points.
    None means that neither is enough, so its depth order must be set by hand.
    """
    if layer.depth_mode == "manual" and layer.manual_distance > 0:
        return {"distance": np.full(len(solve.frames), layer.manual_distance), "points": 0, "source": "manual"}
    if layer.depth_mode == "front" or solve.meta["kind"] not in ("free", "zoom"):
        return None
    p, source = solve.xyz[idx], "points"
    if len(idx) < 5:
        if surface is None or len(surface) < 20:
            return None
        p, source = surface, "scene model"
    z = np.einsum("nj,kj->nk", solve.r[:, 2], p) + solve.t[:, 2:3]
    d = np.median(z, axis=1)
    spread = float(np.median(np.percentile(z, 90, axis=1) - np.percentile(z, 10, axis=1)) / max(np.median(d), 1e-9))
    return {"distance": np.maximum(d, 1e-3), "points": len(p), "source": source, "spread": spread}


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
