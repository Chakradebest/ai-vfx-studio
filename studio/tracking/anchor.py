"""Drift correction: align every tracked point with its appearance in the frame where it was found.

Frame-to-frame optical flow adds up small errors, so a point slides off its feature over a long track. Here each point keeps
a patch from its first frame. After every flow step the patch is aligned again with an affine warp plus brightness and
contrast (inverse compositional Lucas-Kanade), which removes the accumulated error.

A point whose appearance changed too much gets a new patch and a new track id: old and new positions may differ slightly,
and the solver must not treat them as one point.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

MIN_NCC = 0.80
MAX_MISSES = 6


class Anchors:
    def __init__(self, radius: int = 9, iterations: int = 5):
        r = np.arange(-radius, radius + 1, dtype=np.float32)
        v, u = np.meshgrid(r, r, indexing="ij")
        self.u, self.v = u.ravel(), v.ravel()
        self.radius, self.iterations = radius, iterations
        g = np.exp(-(self.u**2 + self.v**2) / (2 * (0.6 * radius) ** 2))
        self.w = (g / g.sum()).astype(np.float32)
        n = len(self.u)
        # Patches live in slots, so dropping a point costs nothing.
        self.slot = np.zeros(0, int)
        self.free: list[int] = []
        self.t = np.zeros((0, n), np.float32)  # template with weighted mean 0 and deviation 1
        self.sd = np.zeros((0, 6, n), np.float32)  # inverse Hessian times weighted steepest descent
        self.a = np.zeros((0, 2, 2), np.float32)  # warp from template to current frame
        self.miss = np.zeros(0, int)
        self.pool = ThreadPoolExecutor(8)

    def keep(self, m: np.ndarray) -> None:
        self.free += self.slot[~m].tolist()
        self.slot, self.a, self.miss = self.slot[m], self.a[m], self.miss[m]

    def _store(self, slots: np.ndarray, t: np.ndarray, sd: np.ndarray) -> None:
        self.t[slots], self.sd[slots] = t, sd

    def _grow(self, size: int) -> None:
        old, n = len(self.t), self.t.shape[1]
        self.t = np.concatenate([self.t, np.zeros((size - old, n), np.float32)])
        self.sd = np.concatenate([self.sd, np.zeros((size - old, 6, n), np.float32)])
        self.free += range(old, size)

    def state(self) -> dict:
        return {"anchor_t": self.t[self.slot], "anchor_sd": self.sd[self.slot], "anchor_a": self.a, "anchor_miss": self.miss}

    def load(self, z) -> None:
        self.a, self.miss = z["anchor_a"], z["anchor_miss"]
        self._place(z["anchor_t"], z["anchor_sd"])

    def _place(self, t: np.ndarray, sd: np.ndarray) -> None:
        if len(self.free) < len(t):
            self._grow(len(self.t) + max(1024, len(t)))
        new = np.array([self.free.pop() for _ in range(len(t))], int)
        self.slot = np.concatenate([self.slot, new])
        if len(new):
            self._store(new, t, sd)

    def _sample(self, img: np.ndarray, p: np.ndarray, a: np.ndarray) -> np.ndarray:
        x = p[:, :1] + a[:, 0, :1] * self.u + a[:, 0, 1:] * self.v
        y = p[:, 1:] + a[:, 1, :1] * self.u + a[:, 1, 1:] * self.v
        return cv2.remap(img, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _normalize(self, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = s - (s @ self.w)[:, None]
        d = np.sqrt((s * s) @ self.w)
        return s / np.maximum(d, 1.0)[:, None], d

    def _make(self, img: np.ndarray, p: np.ndarray):
        eye = np.broadcast_to(np.eye(2, dtype=np.float32), (len(p), 2, 2))
        t, d = self._normalize(self._sample(img, p, eye))
        off = np.array([[0.5, 0], [-0.5, 0], [0, 0.5], [0, -0.5]], np.float32)
        s = [self._sample(img, p + o, eye) for o in off]
        gx, gy = (s[0] - s[1]) / np.maximum(d, 1)[:, None], (s[2] - s[3]) / np.maximum(d, 1)[:, None]
        un, vn = self.u / self.radius, self.v / self.radius
        j = np.stack([gx, gy, gx * un, gx * vn, gy * un, gy * vn], 1)
        jw = j * self.w
        h = jw @ j.transpose(0, 2, 1)
        # Small patches say little about shape, so shape changes are damped and position is not.
        tr = np.trace(h[:, :2, :2], axis1=1, axis2=2)[:, None]
        h[:, np.arange(6), np.arange(6)] += tr * np.array([1e-5, 1e-5, 0.02, 0.02, 0.02, 0.02]) + 1e-6
        return t, (np.linalg.inv(h.astype(np.float64)) @ jw).astype(np.float32), eye.copy()

    def add(self, img: np.ndarray, p: np.ndarray) -> None:
        if len(p):
            img = img.astype(np.float32)  # 8-bit sampling would round every value
            t, sd, a = self._make(img, p)
            self._place(t, sd)
            self.a = np.concatenate([self.a, a])
            self.miss = np.concatenate([self.miss, np.zeros(len(p), int)])

    def correct(self, img: np.ndarray, p: np.ndarray, limit: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
        """Corrected positions, and a mask of points that lost their appearance and were given a new patch."""
        n = len(p)
        if n == 0:
            return p, np.zeros(0, bool)
        q, a, ncc = self._solve(img, p, limit)
        s = np.linalg.svd(a.astype(np.float64), compute_uv=False)
        h, w = img.shape
        ok = (ncc > MIN_NCC) & (np.linalg.norm(q - p, axis=1) < limit) & (s[:, 0] < 2.2) & (s[:, 1] > 0.45) & (s[:, 0] < 2.5 * s[:, 1])
        ok &= (q[:, 0] > 4) & (q[:, 1] > 4) & (q[:, 0] < w - 5) & (q[:, 1] < h - 5)
        self.a[ok] = a[ok]
        self.miss = np.where(ok, 0, self.miss + 1)
        fresh = self.miss > MAX_MISSES
        if fresh.any():
            t, sd, self.a[fresh] = self._make(img.astype(np.float32), p[fresh])
            self._store(self.slot[fresh], t, sd)
            self.miss[fresh] = 0
        return np.where(ok[:, None], q, p).astype(np.float32), fresh

    def _solve(self, img: np.ndarray, p: np.ndarray, limit: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Positions, warps and similarity of all points."""
        img = img.astype(np.float32)
        parts = list(self.pool.map(lambda i: self._align(img, p, i, limit), np.array_split(np.arange(len(p)), min(8, len(p)))))
        return tuple(np.concatenate([x[k] for x in parts]) for k in range(3))

    def _align(self, img: np.ndarray, p: np.ndarray, part: np.ndarray, limit: float):
        p, sd, t = p[part], self.sd[self.slot[part]], self.t[self.slot[part]]
        q, a = p.astype(np.float32).copy(), self.a[part].copy()
        live, r = np.arange(len(p)), self.radius
        for _ in range(self.iterations):
            if not len(live):
                break
            e = self._normalize(self._sample(img, q[live], a[live]))[0] - t[live]
            d = np.matmul(sd[live], e[:, :, None])[:, :, 0]
            m = np.eye(2, dtype=np.float32) + np.stack([d[:, 2], d[:, 3], d[:, 4], d[:, 5]], 1).reshape(-1, 2, 2) / r
            det = m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0]
            fine = det > 0.3
            live, d, m, det = live[fine], d[fine], m[fine], det[fine]
            inv = np.stack([m[:, 1, 1], -m[:, 0, 1], -m[:, 1, 0], m[:, 0, 0]], 1).reshape(-1, 2, 2) / det[:, None, None]
            a[live] = a[live] @ inv
            step = np.einsum("nij,nj->ni", a[live], d[:, :2])
            q[live] -= step
            live = live[(np.abs(step).max(1) > 0.01) & (np.linalg.norm(q[live] - p[live], axis=1) < 2 * limit)]
        return q, a, (self._normalize(self._sample(img, q, a))[0] * t) @ self.w


def make_anchors(tracker_name: str) -> Anchors:
    """On the GPU when the tracker uses it, which was checked when the tracker started."""
    if tracker_name in ("cuda", "hybrid"):
        from studio.gpu.klt_kernels import GpuAnchors
        return GpuAnchors()
    return Anchors()
