"""Pyramidal Lucas-Kanade point tracking: OpenCV on the CPU and an equivalent batched version on the GPU.

Both trackers share one interface, so the pipeline and the tests treat them alike:
    set_frame(gray)        make a frame current; the old current frame becomes the previous one
    detect(mask, limit, existing, min_distance)
    track(points)          previous -> current, returns points, ok, forward-backward error
Point coordinates here are pixel-index based (center of the first pixel is 0, 0) at analysis resolution.
"""

from __future__ import annotations

import logging
import os

import cv2
import numpy as np

from studio.core.errors import StudioError


class CpuTracker:
    name = "cpu"

    def __init__(self, window: int = 21, levels: int = 4, fb_limit: float = 1.0):
        self.window, self.levels, self.fb_limit = window, levels, fb_limit
        self.prev = self.cur = None

    def set_frame(self, gray: np.ndarray) -> None:
        self.prev = self.cur
        self.cur = gray

    def reset(self) -> None:
        self.prev = None

    def detect(self, mask: np.ndarray | None, limit: int, existing: np.ndarray, min_distance: float,
               quality: float = 0.004) -> np.ndarray:
        g = self.cur
        h, w = g.shape
        m = np.full((h, w), 255, np.uint8) if mask is None else mask.copy()
        b = 8
        m[:b], m[-b:], m[:, :b], m[:, -b:] = 0, 0, 0, 0
        for x, y in np.round(existing).astype(int):
            cv2.circle(m, (int(x), int(y)), int(min_distance), 0, -1)
        # Detect per tile so one busy area cannot take every point.
        ty, tx = 4, 6
        per = max(4, int(np.ceil(limit / (tx * ty) * 1.5)))
        out = []
        for j in range(ty):
            for i in range(tx):
                y0, y1, x0, x1 = h * j // ty, h * (j + 1) // ty, w * i // tx, w * (i + 1) // tx
                sub = m[y0:y1, x0:x1]
                if not sub.any():
                    continue
                p = cv2.goodFeaturesToTrack(g[y0:y1, x0:x1], per, quality, min_distance, mask=sub, blockSize=5)
                if p is not None:
                    out.append(p.reshape(-1, 2) + [x0, y0])
        if not out:
            return np.zeros((0, 2), np.float32)
        return _interleave(out, limit)

    def track(self, pts: np.ndarray):
        if len(pts) == 0:
            z = np.zeros(0)
            return pts, z.astype(bool), z
        p0 = pts.astype(np.float32).reshape(-1, 1, 2)
        kw = dict(winSize=(self.window, self.window), maxLevel=self.levels,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        p1, s1, _ = cv2.calcOpticalFlowPyrLK(self.prev, self.cur, p0, None, **kw)
        p2, s2, _ = cv2.calcOpticalFlowPyrLK(self.cur, self.prev, p1, None, **kw)
        fb = np.linalg.norm((p2 - p0).reshape(-1, 2), axis=1)
        p1 = p1.reshape(-1, 2)
        h, w = self.cur.shape
        inside = (p1[:, 0] > 4) & (p1[:, 1] > 4) & (p1[:, 0] < w - 5) & (p1[:, 1] < h - 5)
        ok = (s1.ravel() == 1) & (s2.ravel() == 1) & (fb < self.fb_limit) & inside
        return p1, ok, fb


def _interleave(groups: list[np.ndarray], limit: int) -> np.ndarray:
    """Take the strongest from every tile first."""
    order = np.concatenate([np.arange(len(g)) for g in groups])
    allp = np.concatenate(groups)
    return allp[np.argsort(order, kind="stable")][:limit].astype(np.float32)


class GpuTracker:
    """The same method as compiled CUDA kernels. See studio/gpu/klt_kernels.py."""

    name = "cuda"

    def __init__(self, window: int = 21, levels: int = 4, fb_limit: float = 1.0):
        try:
            from studio.gpu.klt_kernels import GpuKlt
        except ImportError as e:
            raise StudioError("no_warp", "The GPU tracking component is not installed.", "Run: uv sync --extra gpu") from e
        except Exception as e:  # its native library did not load
            logging.getLogger("studio.worker").warning("Warp is not usable: %s", e)
            raise StudioError("no_warp", "The GPU tracking component could not be started.", "Choose CPU only.") from e
        self.core = GpuKlt(window, levels, fb_limit)
        try:  # compile and run once now, so a driver or compiler problem shows up here and not in the middle of a clip
            blank = self.core.pyramid(np.zeros((64, 64), np.uint8))
            self.core.corners(blank, 5, 0.01)
        except Exception as e:
            logging.getLogger("studio.worker").warning("GPU kernels are not usable: %s", e)
            raise StudioError("gpu_kernels", "The GPU tracking kernels could not be started.", "Update the NVIDIA driver, or choose CPU only.") from e
        self.prev = self.cur = None

    def set_frame(self, gray: np.ndarray) -> None:
        old = self.prev
        self.prev = self.cur
        self.cur = self.core.pyramid(gray, old)
        self.shape = gray.shape

    def reset(self) -> None:
        self.prev = None

    def track(self, pts: np.ndarray):
        if len(pts) == 0:
            z = np.zeros(0)
            return pts, z.astype(bool), z
        return self.core.track(self.prev, self.cur, pts)

    def detect(self, mask: np.ndarray | None, limit: int, existing: np.ndarray, min_distance: float,
               quality: float = 0.004) -> np.ndarray:
        data = self.core.corners(self.cur, int(min_distance), quality)
        h, w = self.shape
        if mask is not None and len(data):
            data = data[mask[data[:, 1].astype(int), data[:, 0].astype(int)] > 0]
        if len(existing) and len(data):
            occ = np.zeros((h, w), np.uint8)
            for x, y in np.round(existing).astype(int):
                cv2.circle(occ, (int(x), int(y)), int(min_distance), 1, -1)
            data = data[occ[data[:, 1].astype(int), data[:, 0].astype(int)] == 0]
        if not len(data):
            return np.zeros((0, 2), np.float32)
        data = data[np.argsort(-data[:, 2], kind="stable")]
        tile = (data[:, 1] * 4 // h).astype(int) * 6 + (data[:, 0] * 6 // w).astype(int)
        return _interleave([data[tile == j, :2] for j in range(24) if (tile == j).any()], limit)


class HybridTracker(CpuTracker):
    """Optical flow on the CPU, corner detection on the GPU: the fastest split measured on many-core machines."""

    name = "hybrid"

    def __init__(self, window: int = 21, levels: int = 4, fb_limit: float = 1.0):
        super().__init__(window, levels, fb_limit)
        self.gpu = GpuTracker(window, 0, fb_limit)

    def detect(self, mask, limit, existing, min_distance, quality: float = 0.004) -> np.ndarray:
        self.gpu.set_frame(self.cur)
        return self.gpu.detect(mask, limit, existing, min_distance, quality)


def make_tracker(device: str = "auto", **kw):
    """``auto`` follows the measurements in docs/benchmarks: hybrid with an NVIDIA GPU and eight or more CPU cores,
    all-GPU with fewer cores, CPU without a GPU."""
    kinds = {"cpu": CpuTracker, "cuda": GpuTracker, "hybrid": HybridTracker}
    if device != "auto":
        return kinds[device](**kw)
    try:
        return kinds["hybrid" if (os.cpu_count() or 1) >= 8 else "cuda"](**kw)
    except StudioError:
        return CpuTracker(**kw)
