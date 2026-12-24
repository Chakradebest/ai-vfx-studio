"""Tripod shots: the camera turns but does not travel, so there is no depth to reconstruct."""

from __future__ import annotations

import numpy as np

from studio.core.camera import Intrinsics
from studio.core.transforms import rotvec_to_matrix


def solve_rotation(obs: list[tuple[np.ndarray, np.ndarray]], width: int, height: int, f0: float,
                   fixed_focal: bool, rng_seed: int = 0):
    """Estimate one focal length and a rotation per keyframe from shared tracks.

    obs is a list of (track ids, pixels) per keyframe. Returns (Intrinsics, rotations world-to-camera,
    median error in pixels, relative focal uncertainty).
    """
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix
    from scipy.spatial.transform import Rotation

    n = len(obs)
    rng = np.random.default_rng(rng_seed)
    c = np.array([width / 2, height / 2])
    pairs = []
    for i in range(n):
        for d in (1, 2, 4, 8, 16):
            if i + d < n:
                _, a, b = np.intersect1d(obs[i][0], obs[i + d][0], assume_unique=True, return_indices=True)
                if len(a) >= 12:
                    if len(a) > 80:
                        s = rng.choice(len(a), 80, replace=False)
                        a, b = a[s], b[s]
                    pairs.append((i, i + d, obs[i][1][a] - c, obs[i + d][1][b] - c))
    if not pairs:
        return None

    def rays(uv, f):
        v = np.concatenate([uv, np.full((len(uv), 1), f)], 1)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def chain(f):
        rot = [np.eye(3)]
        step = {(i, j): (a, b) for i, j, a, b in pairs}
        for i in range(1, n):
            ab = step.get((i - 1, i))
            if ab is None:
                rot.append(rot[-1])
                continue
            r, _ = Rotation.align_vectors(rays(ab[1], f), rays(ab[0], f))
            rot.append(r.as_matrix() @ rot[-1])
        return Rotation.from_matrix(np.array(rot)).as_rotvec()

    count = [2 * len(p[2]) for p in pairs]
    sp = lil_matrix((sum(count), 3 * n + 1), dtype=int)
    o = 0
    for (i, j, *_), m in zip(pairs, count):
        sp[o:o + m, 3 * i:3 * i + 3] = 1
        sp[o:o + m, 3 * j:3 * j + 3] = 1
        sp[o:o + m, -1] = 1
        o += m

    def residual(x):
        f = f0 if fixed_focal else f0 * np.exp(x[-1])
        rot = rotvec_to_matrix(x[:-1].reshape(n, 3))
        out = []
        for i, j, a, b in pairs:
            q = np.concatenate([a, np.full((len(a), 1), f)], 1) @ (rot[j] @ rot[i].T).T
            z = np.where(q[:, 2:] > 1e-3 * f, q[:, 2:], 1e-3 * f)
            out.append((q[:, :2] / z * f - b).ravel())
        return np.concatenate(out)

    best = None
    for g in ([1.0] if fixed_focal else [0.7, 1.0, 1.6]):
        x0 = np.append(chain(f0 * g).ravel(), 0 if fixed_focal else np.log(g))
        s = least_squares(residual, x0, jac_sparsity=sp, loss="soft_l1", f_scale=1.0, max_nfev=60, x_scale="jac")
        if best is None or s.cost < best.cost:
            best = s
    f = f0 if fixed_focal else float(f0 * np.exp(best.x[-1]))
    e = np.linalg.norm(residual(best.x).reshape(-1, 2), axis=1)
    med = float(np.median(e))
    if fixed_focal:
        unc = 0.0
    else:
        j = np.asarray(best.jac.todense()) if hasattr(best.jac, "todense") else best.jac
        h = j.T @ j
        h[:3, :3] += np.eye(3) * 1e6 * max(1.0, np.trace(h) / len(h))  # gauge: first rotation is the reference
        cov = np.linalg.pinv(h) * max(med, 0.1) ** 2
        unc = float(np.sqrt(max(cov[-1, -1], 0)))
    r = rotvec_to_matrix(best.x[:-1].reshape(n, 3))
    r = r @ r[0].T
    return Intrinsics.simple(width, height, f), r, med, unc
