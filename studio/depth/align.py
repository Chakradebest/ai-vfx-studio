"""Tie relative AI depth to the solved scene.

The model predicts inverse depth up to an unknown scale and offset per image. Solved points give true
scene distances at many pixels, so each frame gets a robust fit  1/z = a * prediction + b.
The remaining error against those points is reported as the confidence of the frame.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from studio.tracking.solver import UNSOLVED, Solve


def sample(img: np.ndarray, uv: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = img.shape
    m = (uv * [w / width, h / height] - 0.5).astype(np.float32)
    n = len(m)
    m = np.concatenate([m, np.zeros((-n % 1024, 2), np.float32)]).reshape(-1, 1024, 2)  # OpenCV allows at most 32,767 rows
    return cv2.remap(img.astype(np.float32), m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()[:n]


def visible_points(solve: Solve, i: int, width: int, height: int, min_conf: float = 0.2):
    uv, z = solve.project(i)
    ok = (z > 0) & np.isfinite(uv).all(1) & (solve.conf >= min_conf)
    n = np.nan_to_num(uv, nan=-1)
    ok &= (n[:, 0] >= 0) & (n[:, 1] >= 0) & (n[:, 0] < width) & (n[:, 1] < height)
    return np.flatnonzero(ok), uv[ok], z[ok]


def fit_frame(pred: np.ndarray, uv: np.ndarray, z: np.ndarray, width: int, height: int):
    """Robust (a, b) and the median relative depth error, or None when there are too few points.

    Projected points may be hidden behind nearer surfaces; the robust weights discount them.
    """
    if len(z) < 20:
        return None
    x, y = sample(pred, uv, width, height), 1 / z
    w = np.ones(len(x))
    a = b = 0.0
    for _ in range(20):
        sw, mx, my = w.sum(), np.average(x, weights=w), np.average(y, weights=w)
        var = (w * (x - mx) ** 2).sum() / sw
        if var < 1e-12:
            return None
        a = (w * (x - mx) * (y - my)).sum() / sw / var
        b = my - a * mx
        r = (a * x + b - y) * z  # relative error
        s = 1.4826 * np.median(np.abs(r)) + 1e-6
        w = 1 / (1 + (r / (2 * s)) ** 2) ** 2
    if a <= 0:
        return None
    return float(a), float(b), float(np.median(np.abs(r)))


def fit_clip(solve: Solve, frames: np.ndarray, load, width: int, height: int, smooth: float = 6.0, known: dict | None = None) -> dict:
    """Fit every frame, then smooth a and b over time so aligned depth does not flicker. known holds fits that were made earlier."""
    n = len(frames)
    a, b, err = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    if solve.meta["kind"] in ("free", "zoom"):
        def one(j: int):
            if known and int(frames[j]) in known:
                return known[int(frames[j])]
            i = solve.index(int(frames[j]))
            pred = None if solve.status[i] == UNSOLVED else load(int(frames[j]))
            if pred is None:
                return None
            _, uv, z = visible_points(solve, i, width, height)
            return fit_frame(pred, uv, z, width, height)

        with ThreadPoolExecutor(6) as pool:
            for k in range(0, n, 48):  # small groups keep cancellation quick
                part = range(k, min(n, k + 48))
                for j, r in zip(part, pool.map(one, part)):
                    if r:
                        a[j], b[j], err[j] = r
    ok = np.isfinite(a)
    if ok.sum() == 0:
        return {"frames": frames, "a": a, "b": b, "error": err, "aligned": False}
    x = np.arange(n)
    a, b = np.interp(x, x[ok], a[ok]), np.interp(x, x[ok], b[ok])
    if ok.sum() > 5 and smooth > 0:
        from scipy.ndimage import gaussian_filter1d, median_filter
        a = gaussian_filter1d(median_filter(a, 5, mode="nearest"), smooth, mode="nearest")
        b = gaussian_filter1d(median_filter(b, 5, mode="nearest"), smooth, mode="nearest")
    return {"frames": frames, "a": a, "b": b, "error": err, "aligned": True}


def to_scene_depth(pred: np.ndarray, a: float, b: float, far: float) -> np.ndarray:
    """Distance along the viewing axis in solver units. Sky and anything beyond ``far`` becomes ``far``."""
    inv = a * pred.astype(np.float32) + b
    return np.where(inv > 1 / far, 1 / np.maximum(inv, 1 / far), far).astype(np.float32)
