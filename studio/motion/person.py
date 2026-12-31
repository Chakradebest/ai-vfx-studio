"""Where somebody stands and how much room they take, from their outline. For people, animals and everything else that bends.

They have no stiff shape to follow. But they are upright and touch the ground, so the lowest place of the outline says where they are, and
an upright picture of them at that place says how tall and wide they are. That is enough to stop, push and hide other things.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from studio.core.transforms import apply_similarity
from studio.motion.follow import box_of
from studio.motion.locate import pinhole
from studio.motion.outline import drop
from studio.scene.stereo import scene_cameras
from studio.tracking.solver import UNSOLVED, Solve

PARTS = 9  # slices from the feet to the head


def stand(info: dict, solve: Solve, alignment: np.ndarray, frames: np.ndarray, mask_of, ground) -> dict | None:
    """Per frame the middle, and per slice its middle, half width and height in scene units. None when nobody can be placed.

    frames are those with an outline. "away" is the distance from the camera along its axis.
    """
    if ground is None or solve.meta["kind"] not in ("free", "zoom"):
        return None
    r, t, eyes, _ = scene_cameras(solve, alignment)
    w = info["width"]
    seen = []
    for f in frames:
        i = solve.index(int(f))
        m = mask_of(int(f))
        b = None if m is None or solve.status[i] == UNSOLVED else box_of(m)
        if b is None or (m > 127).sum() < 40:
            continue
        # Specks elsewhere are not a foot.
        n, lab, st, _ = cv2.connectedComponentsWithStats((m > 127).astype(np.uint8), connectivity=8)
        if n > 2:
            keep = st[:, cv2.CC_STAT_AREA] > 0.08 * st[1:, cv2.CC_STAT_AREA].max()
            keep[0] = False
            m = keep[lab].astype(np.uint8) * 255
            b = box_of(m)
        whole = b[3] < m.shape[0] - 3 and b[0] > 2 and b[2] < m.shape[1] - 3
        rows = np.linspace(b[1], b[3], PARTS + 1)
        cut = []
        for a, z in zip(rows[:-1], rows[1:]):
            x = np.flatnonzero((m[int(a):max(int(a) + 1, int(np.ceil(z)))] > 127).any(0))
            cut.append((np.percentile(x, 4), np.percentile(x, 96) + 1) if len(x) else (np.nan, np.nan))
        # The feet swing back and forth, the upper body does not. So it says where somebody is from left to right, the feet how far away.
        upper = [(u + v) / 2 for u, v in cut[2:PARTS // 2 + 1] if np.isfinite(u)]
        q = np.array([[np.median(upper) if upper else (b[0] + b[2]) / 2, b[3]], *([(u, y) for (u, _), y in zip(cut, (rows[:-1] + rows[1:]) / 2)]), *([(v, y) for (_, v), y in zip(cut, (rows[:-1] + rows[1:]) / 2)]),
                      [(b[0] + b[2]) / 2, b[1]]], float) * w / m.shape[1]
        n = pinhole(solve, np.full(len(q), i), np.nan_to_num(q))
        ray = np.concatenate([n, np.ones((len(n), 1))], 1) @ r[i]
        foot = drop(eyes[i], ray[:1], ground, 0.0)[0]
        seen.append((int(f), i, ray, foot if whole else np.full(3, np.nan), np.isfinite(q[1:1 + PARTS, 0])))
    fs = np.array([s[0] for s in seen])
    if len(fs) < 5:
        return None
    foot = np.array([s[3] for s in seen])
    ok = np.isfinite(foot).all(1)
    if ok.sum() < 5:
        return None
    foot = _along(fs, fs[ok], foot[ok])
    mid, half, high = np.full((len(fs), PARTS, 3), np.nan), np.full((len(fs), PARTS), np.nan), np.zeros(len(fs))
    away = np.empty(len(fs))
    for j, (_, i, ray, _, has) in enumerate(seen):
        n = eyes[i] - foot[j]
        n[2] = 0
        n /= max(np.linalg.norm(n), 1e-9)  # an upright sheet through the feet that faces the camera
        side = np.array([-n[1], n[0], 0])
        den = ray @ n
        p = eyes[i] + ray * (((foot[j] - eyes[i]) @ n) / np.where(np.abs(den) < 1e-9, 1e-9, den))[:, None]
        left, right, top = p[1:1 + PARTS], p[1 + PARTS:1 + 2 * PARTS], p[-1]
        mid[j], half[j] = (left + right) / 2, np.abs((right - left) @ side) / 2
        mid[j][~has] = np.nan
        half[j][~has] = np.nan
        high[j] = top[2] - foot[j, 2]
        away[j] = (r[i, 2] @ foot[j]) + t[i, 2]
    tall = float(np.median(high))
    if not np.isfinite(tall) or tall <= 0 or (away <= 0).any():
        return None
    wide = np.nanpercentile(half, 70, axis=0)
    wide = np.where(np.isfinite(wide), np.minimum(wide, tall), 0.1 * tall)
    offset = mid - foot[:, None]
    for k in range(PARTS):
        good = np.isfinite(offset[:, k, 0])
        if good.sum() < 2:
            offset[:, k] = 0
        else:
            for c in range(3):
                offset[:, k, c] = np.interp(fs, fs[good], offset[good, k, c])
    offset = gaussian_filter1d(median_filter(offset, (5, 1, 1), mode="nearest"), 1.0, axis=0, mode="nearest")
    offset[:, :, 2] = tall * (1 - (np.arange(PARTS) + 0.5) / PARTS)
    turn = np.unwrap(np.arctan2(eyes[[s[1] for s in seen], 1] - foot[:, 1], eyes[[s[1] for s in seen], 0] - foot[:, 0]))
    return {"frames": fs, "foot": foot, "middle": foot[:, None] + offset, "half": np.stack([np.minimum(wide, 0.13 * tall), wide, np.full(PARTS, tall / PARTS / 2)], 1),
            "turn": gaussian_filter1d(turn, 2, mode="nearest"), "tall": tall, "away": away}


def _along(at: np.ndarray, known: np.ndarray, p: np.ndarray) -> np.ndarray:
    """A calm path through known places. Who walks out of the picture keeps going the same way."""
    p = gaussian_filter1d(median_filter(p, (7, 1), mode="nearest"), 4.0, axis=0, mode="nearest") if len(p) > 8 else p
    out = np.stack([np.interp(at, known, p[:, k]) for k in range(3)], 1)
    n = min(12, len(known))
    for side, part in ((at < known[0], slice(0, n)), (at > known[-1], slice(-n, None))):
        if side.any() and n >= 6:
            x, y = known[part].astype(float), p[part]
            v = ((x - x.mean())[:, None] * (y - y.mean(0))).sum(0) / ((x - x.mean()) ** 2).sum()
            end = known[0] if side[0] else known[-1]
            e = p[0] if side[0] else p[-1]
            out[side, :2] = (e + v * np.clip(at[side] - end, -20, 20)[:, None])[:, :2]
    return out


def solver_distance(d: dict, solve: Solve, alignment: np.ndarray) -> np.ndarray:
    """Distance along the camera axis for every frame of the solve, in solver units."""
    p = apply_similarity(np.linalg.inv(alignment), d["foot"])
    out = np.empty(len(solve.frames))
    j = np.clip(np.searchsorted(d["frames"], solve.frames), 0, len(p) - 1)
    for i in range(len(out)):
        out[i] = solve.r[i, 2] @ p[j[i]] + solve.t[i, 2]
    return np.maximum(out, 1e-3)
