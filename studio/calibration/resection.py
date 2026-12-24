"""Batched camera pose refinement against known 3D points.

All frames are solved together with vectorized Gauss-Newton (Levenberg damping, Cauchy weights), which
is what makes solving every frame of a long, high frame rate clip practical.
"""

from __future__ import annotations

import numpy as np

from studio.core.camera import Intrinsics
from studio.core.transforms import rotvec_to_matrix


def _project_jac(k: Intrinsics, f: np.ndarray, pc: np.ndarray):
    """Pixels, d(pixel)/d(camera point) (N,2,3) and distorted normalized coordinates. f is per observation."""
    z = np.where(pc[:, 2] > 1e-6, pc[:, 2], np.nan)
    x, y = pc[:, 0] / z, pc[:, 1] / z
    r2 = x * x + y * y
    rad = 1 + r2 * (k.k1 + r2 * k.k2)
    dr = 2 * k.k1 + 4 * k.k2 * r2  # d(rad)/dx = x * dr
    xd = x * rad + 2 * k.p1 * x * y + k.p2 * (r2 + 2 * x * x)
    yd = y * rad + k.p1 * (r2 + 2 * y * y) + 2 * k.p2 * x * y
    a = rad + x * x * dr + 2 * k.p1 * y + 6 * k.p2 * x
    b = x * y * dr + 2 * k.p1 * x + 2 * k.p2 * y
    d = rad + y * y * dr + 6 * k.p1 * y + 2 * k.p2 * x
    asp = k.fy / k.fx
    fx, fy = f, f * asp
    j = np.empty((len(pc), 2, 3))
    j[:, 0, 0], j[:, 0, 1], j[:, 0, 2] = fx * a / z, fx * b / z, -fx * (a * x + b * y) / z
    j[:, 1, 0], j[:, 1, 1], j[:, 1, 2] = fy * b / z, fy * d / z, -fy * (b * x + d * y) / z
    uv = np.stack([fx * xd + k.cx, fy * yd + k.cy], 1)
    return uv, j, np.stack([xd, yd * asp], 1)


def reprojection(k: Intrinsics, r, t, idx, xyz, uv, focal=None) -> np.ndarray:
    pc = np.einsum("nij,nj->ni", r[idx], xyz) + t[idx]
    f = np.full(len(idx), k.fx) if focal is None else focal[idx]
    p, _, _ = _project_jac(k, f, pc)
    return np.linalg.norm(p - uv, axis=1)


def refine_poses(k: Intrinsics, r: np.ndarray, t: np.ndarray, idx: np.ndarray, xyz: np.ndarray, uv: np.ndarray,
                 iterations: int = 12, scale: float = 1.0, fix_translation: bool = False,
                 focal: np.ndarray | None = None, refine_focal: bool = False, focal_prior: float = 0.0):
    """Refine world-to-camera poses r (F,3,3), t (F,3).

    idx maps every observation to its frame, xyz are its world points, uv its pixels, scale the Cauchy width in pixels.
    Returns r, t, focal. Frames keep a step only when it lowers their robust cost.
    """
    nf = len(r)
    r, t = r.copy(), t.copy()
    f = np.full(nf, k.fx) if focal is None else focal.copy()
    f0 = f.copy()
    dim = 7 if refine_focal else 6
    lam = np.full(nf, 1e-4)
    iu = np.triu_indices(dim)

    def cost(rr, tt, ff):
        e = reprojection(k, rr, tt, idx, xyz, uv, ff)
        e = np.where(np.isfinite(e), e, 1e4)
        c = np.bincount(idx, np.log1p((e / scale) ** 2), nf)
        if refine_focal and focal_prior:
            c += focal_prior * ((ff - f0) / f0) ** 2
        return c

    cur = cost(r, t, f)
    for _ in range(iterations):
        pc_r = np.einsum("nij,nj->ni", r[idx], xyz)
        pc = pc_r + t[idx]
        p, jp, dist = _project_jac(k, f[idx], pc)
        e = p - uv
        good = np.isfinite(e).all(1)
        e[~good] = 0
        w = np.where(good, 1 / (1 + (e * e).sum(1) / scale**2), 0) / scale**2
        jac = np.zeros((len(idx), 2, dim))
        if not fix_translation:
            jac[:, :, 3:6] = jp
        # rotation is a left perturbation of R only: d(pc) = w x (R X)
        x, y, z = pc_r.T
        jac[:, :, 0] = -jp[:, :, 1] * z[:, None] + jp[:, :, 2] * y[:, None]
        jac[:, :, 1] = jp[:, :, 0] * z[:, None] - jp[:, :, 2] * x[:, None]
        jac[:, :, 2] = -jp[:, :, 0] * y[:, None] + jp[:, :, 1] * x[:, None]
        if refine_focal:
            jac[:, :, 6] = dist
        jac[~good] = 0
        h = np.zeros((nf, dim, dim))
        for a, b in zip(*iu):
            v = np.bincount(idx, w * (jac[:, 0, a] * jac[:, 0, b] + jac[:, 1, a] * jac[:, 1, b]), nf)
            h[:, a, b] = h[:, b, a] = v
        g = np.stack([np.bincount(idx, w * (jac[:, 0, a] * e[:, 0] + jac[:, 1, a] * e[:, 1]), nf) for a in range(dim)], 1)
        if refine_focal and focal_prior:
            h[:, 6, 6] += focal_prior / f0**2
            g[:, 6] += focal_prior * (f - f0) / f0**2
        diag = np.einsum("nii->ni", h)
        h2 = h + (lam[:, None] * diag + 1e-12)[:, :, None] * np.eye(dim)
        if fix_translation:
            h2[:, 3:6, 3:6] += np.eye(3)
        empty = diag[:, 0] <= 0
        h2[empty] = np.eye(dim)
        step = -np.linalg.solve(h2, g[..., None])[..., 0]
        r2 = rotvec_to_matrix(step[:, :3]) @ r
        t2 = t + step[:, 3:6]
        f2 = f + step[:, 6] if refine_focal else f
        f2 = np.clip(f2, 0.2 * f0, 5 * f0)
        new = cost(r2, t2, f2)
        better = new <= cur
        r[better], t[better], f[better] = r2[better], t2[better], f2[better]
        gain = np.where(better, cur - new, 0)
        cur = np.where(better, new, cur)
        lam = np.where(better, np.maximum(lam * 0.3, 1e-8), np.minimum(lam * 10, 1e4))
        if better.any() and gain.max() < 1e-6 * max(1.0, cur.max()):
            break
    return r, t, f


def refine_points(k: Intrinsics, r: np.ndarray, t: np.ndarray, idx: np.ndarray, pi: np.ndarray, xyz: np.ndarray, uv: np.ndarray,
                  scale: float = 1.0, iterations: int = 3) -> np.ndarray:
    """Refine all points against fixed cameras. idx and pi map each observation to its camera and point."""
    xyz = xyz.copy()
    n = len(xyz)

    def cost(x):
        e = reprojection(k, r, t, idx, x[pi], uv)
        return np.bincount(pi, np.log1p((np.where(np.isfinite(e), e, 1e4) / scale) ** 2), n)

    cur = cost(xyz)
    for _ in range(iterations):
        pc = np.einsum("nij,nj->ni", r[idx], xyz[pi]) + t[idx]
        p, jp, _ = _project_jac(k, np.full(len(idx), k.fx), pc)
        e = p - uv
        good = np.isfinite(e).all(1)
        e[~good], jp[~good] = 0, 0
        w = 1 / (1 + (e * e).sum(1) / scale**2)
        j = jp @ r[idx]
        h, g = np.zeros((n, 3, 3)), np.zeros((n, 3))
        for a in range(3):
            g[:, a] = np.bincount(pi, w * (j[:, 0, a] * e[:, 0] + j[:, 1, a] * e[:, 1]), n)
            for b in range(a, 3):
                h[:, a, b] = h[:, b, a] = np.bincount(pi, w * (j[:, 0, a] * j[:, 0, b] + j[:, 1, a] * j[:, 1, b]), n)
        d = np.einsum("nii->n", h)[:, None, None]
        step = np.linalg.solve(h + (1e-6 * d + 1e-12) * np.eye(3), g[..., None])[..., 0]
        new = xyz - step
        c = cost(new)
        better = c < cur
        xyz[better], cur[better] = new[better], c[better]
    return xyz


def frame_stats(k: Intrinsics, r, t, idx, xyz, uv, focal=None, inlier_px: float = 3.0):
    """Per frame: median error of inliers, inlier count, observation count. Also per-observation error."""
    nf = len(r)
    e = reprojection(k, r, t, idx, xyz, uv, focal)
    e = np.where(np.isfinite(e), e, np.inf)
    ok = e < inlier_px
    n_in = np.bincount(idx[ok], minlength=nf)
    n = np.bincount(idx, minlength=nf)
    order = np.lexsort((e[ok], idx[ok]))
    es, fs = e[ok][order], idx[ok][order]
    first = np.concatenate([[0], np.cumsum(n_in)])
    med = np.full(nf, np.nan)
    has = n_in > 0
    med[has] = es[(first[:-1] + (n_in - 1) // 2)[has]]
    del fs
    return med, n_in, n, e
