"""Rolling shutter: most phones and cameras read the picture row by row, so rows of one frame show different moments.

The readout time is measured from the footage: point positions are moved along their own tracks to the moment of the middle
row, for several readout times, and the one that lets a single rigid camera explain them best wins. The correction needs no
motion model for the camera, because the tracks already say how every point moves.
"""

from __future__ import annotations

import numpy as np

GRID = (-0.4, 0.0, 0.4, 0.8)


def row_position(xy: np.ndarray, info: dict) -> np.ndarray:
    """Readout order from -0.5 (first row) to 0.5 (last row), also for footage that is displayed rotated."""
    x, y = xy[:, 0] / info["width"] - 0.5, xy[:, 1] / info["height"] - 0.5
    return {0: y, 90: -x, 180: -y, 270: x}[info.get("rotation", 0)]


class RowTiming:
    """Observations of tracked frames, moved to the time of the middle row. ``readout`` is in units of the frame interval."""

    def __init__(self, obs_at, frames: np.ndarray, info: dict):
        self.obs_at, self.frames, self.info = obs_at, frames, info
        self.readout = 0.0

    def shift(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Ids, positions, and the movement of every point between the middle row's time and its own, for readout 1."""
        ids, xy = self.obs_at(i)
        lo_x, lo_t = xy.copy(), np.full(len(xy), float(self.frames[i]))
        hi_x, hi_t = lo_x.copy(), lo_t.copy()
        for j, x, t in ((i - 1, lo_x, lo_t), (i + 1, hi_x, hi_t)):
            if 0 <= j < len(self.frames):
                ids2, xy2 = self.obs_at(j)
                _, a, b = np.intersect1d(ids, ids2, assume_unique=True, return_indices=True)
                x[a], t[a] = xy2[b], self.frames[j]
        v = (hi_x - lo_x) / np.maximum(hi_t - lo_t, 1)[:, None]
        return ids, xy, v * row_position(xy, self.info)[:, None]

    def at(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        if self.readout == 0:
            return self.obs_at(i)
        ids, xy, d = self.shift(i)
        return ids, xy - np.float32(self.readout) * d

    def estimate(self, cost) -> tuple[float, float]:
        """Best readout and how much it lowers the cost. ``cost(readout)`` fits a camera and returns its robust error."""
        c = {g: cost(g) for g in GRID}
        g = min(c, key=c.get)
        if g == max(GRID):
            c[1.2] = cost(1.2)
            g = min(c, key=c.get)
        xs = sorted(c)
        k = xs.index(g)
        best = g
        if 0 < k < len(xs) - 1:
            x, y = np.array(xs[k - 1:k + 2]), np.array([c[v] for v in xs[k - 1:k + 2]])
            a, b, _ = np.polyfit(x, y, 2)
            if a > 0:
                best = float(np.clip(-b / (2 * a), x[0], x[2]))
        return best, 1 - c[g] / c[0.0]
