"""The path of something small on the ground, from its outline alone. Rougher than points, but a far car has too few of those."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from studio.core.errors import StudioError
from studio.jobs.context import JobContext
from studio.motion.follow import box_of
from studio.motion.locate import pinhole
from studio.scene.stereo import scene_cameras
from studio.tracking.solver import Solve


def drop(eye: np.ndarray, ray: np.ndarray, ground, up: float) -> np.ndarray:
    """Where rays (n, 3) from an eye meet the ground raised by a height. Not a number where they do not."""
    z = np.full(len(ray), np.nan)
    level = np.zeros(len(ray))
    for _ in range(12):
        z = np.where(ray[:, 2] < -1e-3, (level + up - eye[2]) / np.minimum(ray[:, 2], -1e-3), np.nan)
        ok = np.isfinite(z) & (z > 0)
        if not ok.any():
            break
        level[ok] = ground((eye + ray[ok] * z[ok, None])[:, :2])
    z[~(z > 0)] = np.nan
    return eye + ray * z[:, None]


def locate(info: dict, solve: Solve, alignment: np.ndarray, frames: np.ndarray, mask_of, ground, ctx: JobContext) -> dict:
    if ground is None:
        raise StudioError("few_features", "Too few points could be followed on this object.", "Choose an object that is larger in the picture, or set the ground in Scene first.")
    r, t, eyes, _ = scene_cameras(solve, alignment)
    w = info["width"]
    rays, cut = {}, set()
    for f in frames:
        ctx.check()
        m = mask_of(int(f))
        b = None if m is None else box_of(m)
        if b is None:
            continue
        if b[0] < 2 or b[1] < 2 or b[2] > m.shape[1] - 2 or b[3] > m.shape[0] - 2:
            cut.add(int(f))
        cs, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        mo = cv2.moments(c)
        if mo["m00"] < 4:
            continue
        q = np.concatenate([[[mo["m10"] / mo["m00"], mo["m01"] / mo["m00"]]], c[:: max(1, len(c) // 80), 0]]) + 0.5
        i = solve.index(int(f))
        n = pinhole(solve, np.full(len(q), i), q.astype(float) * w / m.shape[1])
        rays[int(f)] = i, np.concatenate([n, np.ones((len(n), 1))], 1) @ r[i]
    use = [f for f in rays if f not in cut] or list(rays)
    if len(use) < 5:
        raise StudioError("object_lost", "The object could not be followed.", "Draw the box on a frame where it is fully visible.")
    high = 0.0
    fs = np.array(sorted(rays))
    for _ in range(3):
        mid = np.array([drop(eyes[rays[f][0]], rays[f][1][:1], ground, high / 2)[0] for f in fs])
        ok = np.isfinite(mid).all(1) & np.isin(fs, use)
        if ok.sum() < 5:
            raise StudioError("object_lost", "The object does not stand on the ground.", "Choose “It flies or falls”, or an object that is larger in the picture.")
        xy = np.stack([np.interp(frames, fs[ok], mid[ok, k]) for k in (0, 1)], 1)
        xy = gaussian_filter1d(median_filter(xy, (5, 1), mode="nearest"), 2.5, axis=0, mode="nearest")
        size = []
        yaw = heading(xy)
        for f in use[:: max(1, len(use) // 25)]:
            i, ray = rays[f]
            p = drop(eyes[i], ray[1:], ground, high / 2)[:, :2] - xy[np.searchsorted(frames, f)]
            a = yaw[np.searchsorted(frames, f)]
            along, across = p @ [np.cos(a), np.sin(a)], p @ [-np.sin(a), np.cos(a)]
            if np.isfinite(along).all():
                size.append((np.ptp(along), np.ptp(across)))
        long, wide = np.median(np.array(size), axis=0)
        high = 0.7 * min(long, wide)
    z = ground(xy)
    m = np.tile(np.eye(4), (len(frames), 1, 1))
    m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1] = np.cos(yaw), -np.sin(yaw), np.sin(yaw), np.cos(yaw)
    m[:, :2, 3], m[:, 2, 3] = xy, gaussian_filter1d(z, 4, mode="nearest")
    return {"matrix": m, "size": np.array([long, wide, high]), "facts": {"mode": "ground", "size_from": "outline", "size_unsure": 0.15, "error_px": None, "points": 0, "still": []}}


def heading(xy: np.ndarray) -> np.ndarray:
    """The direction of travel. While it stands, the direction it came from or leaves in."""
    v = np.gradient(gaussian_filter1d(xy, 4, axis=0, mode="nearest"), axis=0)
    speed = np.linalg.norm(v, axis=1)
    ok = speed > max(0.25 * np.percentile(speed, 90), 1e-9)
    if not ok.any():
        return np.zeros(len(xy))
    a = np.unwrap(np.arctan2(v[ok, 1], v[ok, 0]))
    out = np.interp(np.arange(len(xy)), np.flatnonzero(ok), a)
    return gaussian_filter1d(out, 3, mode="nearest")
