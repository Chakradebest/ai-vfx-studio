"""Rigid and similarity transforms. Pure NumPy, float64, row-major matrices acting on column vectors."""

from __future__ import annotations

import numpy as np

# Flip between computer-vision camera axes (x right, y down, z forward)
# and Blender camera axes (x right, y up, looking along -z).
CV_TO_BLENDER_CAM = np.diag([1.0, -1.0, -1.0, 1.0])


def rotvec_to_matrix(rv: np.ndarray) -> np.ndarray:
    """Rodrigues for (..., 3) rotation vectors."""
    rv = np.asarray(rv, float)
    theta2 = np.sum(rv * rv, axis=-1)[..., None, None]
    theta = np.sqrt(theta2)
    k = skew(rv)
    small = theta2 < 1e-12
    safe = np.where(small, 1.0, theta)
    a = np.where(small, 1 - theta2 / 6, np.sin(safe) / safe)
    b = np.where(small, 0.5 - theta2 / 24, (1 - np.cos(safe)) / np.where(small, 1.0, theta2))
    return np.eye(3) + a * k + b * (k @ k)


def skew(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, float)
    m = np.zeros(v.shape[:-1] + (3, 3))
    m[..., 0, 1], m[..., 0, 2] = -v[..., 2], v[..., 1]
    m[..., 1, 0], m[..., 1, 2] = v[..., 2], -v[..., 0]
    m[..., 2, 0], m[..., 2, 1] = -v[..., 1], v[..., 0]
    return m


def matrix_to_quat(r: np.ndarray) -> np.ndarray:
    """(..., 3, 3) to unit quaternions (..., 4) as w, x, y, z with w >= 0."""
    r = np.asarray(r, float)
    m = r.reshape(-1, 3, 3)
    t = np.trace(m, axis1=1, axis2=2)
    cand = np.stack([t, m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]], 1)
    pick = np.argmax(cand, 1)
    q = np.empty((len(m), 4))
    for i in range(4):
        s = pick == i
        a = m[s]
        if not len(a):
            continue
        if i == 0:
            q[s] = np.stack([1 + t[s], a[:, 2, 1] - a[:, 1, 2], a[:, 0, 2] - a[:, 2, 0], a[:, 1, 0] - a[:, 0, 1]], 1)
        else:
            j, k, m3 = i - 1, i % 3, (i + 1) % 3
            out = np.empty((len(a), 4))
            out[:, 0] = a[:, m3, k] - a[:, k, m3]
            out[:, 1 + j] = 1 + a[:, j, j] - a[:, k, k] - a[:, m3, m3]
            out[:, 1 + k] = a[:, k, j] + a[:, j, k]
            out[:, 1 + m3] = a[:, m3, j] + a[:, j, m3]
            q[s] = out
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1
    return q.reshape(r.shape[:-2] + (4,))


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def rotation_angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.swapaxes(a, -1, -2) @ b
    # atan2 stays accurate for tiny angles, unlike arccos of the trace.
    v = np.stack([d[..., 2, 1] - d[..., 1, 2], d[..., 0, 2] - d[..., 2, 0], d[..., 1, 0] - d[..., 0, 1]], -1)
    return np.degrees(np.arctan2(np.linalg.norm(v, axis=-1), np.trace(d, axis1=-2, axis2=-1) - 1))


def interpolate_poses(t_key: np.ndarray, r_key: np.ndarray, c_key: np.ndarray, t: np.ndarray):
    """Interpolate camera rotations (spline over SO(3)) and centers (cubic) at times t.

    Falls back to slerp and linear with fewer than four keys. Times outside the keys are clamped.
    """
    from scipy.interpolate import CubicSpline, interp1d
    from scipy.spatial.transform import Rotation, RotationSpline, Slerp

    t_key = np.asarray(t_key, float)
    t = np.clip(np.asarray(t, float), t_key[0], t_key[-1])
    if len(t_key) == 1:
        return np.repeat(r_key[:1], len(t), 0), np.repeat(c_key[:1], len(t), 0)
    rot = Rotation.from_matrix(r_key)
    if len(t_key) >= 4:
        return RotationSpline(t_key, rot)(t).as_matrix(), CubicSpline(t_key, c_key)(t)
    return Slerp(t_key, rot)(t).as_matrix(), interp1d(t_key, c_key, axis=0)(t)


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares similarity (s, R, t) with dst ~ s R src + t."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    u, d, vt = np.linalg.svd(b.T @ a / len(src))
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1
    r = u @ s @ vt
    var = (a * a).sum() / len(src)
    scale = float(np.trace(np.diag(d) @ s) / var) if with_scale and var > 0 else 1.0
    return scale, r, md - scale * r @ ms


def similarity_matrix(scale: float, r: np.ndarray, t: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = scale * np.asarray(r)
    m[:3, 3] = t
    return m


def decompose_similarity(m: np.ndarray):
    m = np.asarray(m, float)
    s = float(np.cbrt(np.linalg.det(m[:3, :3])))
    return s, m[:3, :3] / s, m[:3, 3].copy()


def w2c_to_c2w(r_wc: np.ndarray, t_wc: np.ndarray) -> np.ndarray:
    """World-to-camera (N,3,3),(N,3) to camera-to-world (N,4,4), same camera axes."""
    r_wc = np.asarray(r_wc, float)
    m = np.zeros(r_wc.shape[:-2] + (4, 4))
    rt = np.swapaxes(r_wc, -1, -2)
    m[..., :3, :3] = rt
    m[..., :3, 3] = -np.einsum("...ij,...j->...i", rt, t_wc)
    m[..., 3, 3] = 1
    return m


def cv_poses_to_blender(r_wc: np.ndarray, t_wc: np.ndarray, align: np.ndarray | None = None) -> np.ndarray:
    """Solver poses to Blender ``matrix_world`` after applying the scene alignment similarity.

    The similarity scales camera positions; the returned matrices keep unit-scale rotations.
    """
    c2w = w2c_to_c2w(r_wc, t_wc)
    if align is not None:
        s, r, t = decompose_similarity(align)
        out = c2w.copy()
        out[..., :3, :3] = r @ c2w[..., :3, :3]
        out[..., :3, 3] = s * c2w[..., :3, 3] @ r.T + t
        c2w = out
    return c2w @ CV_TO_BLENDER_CAM


def blender_to_cv_poses(m: np.ndarray):
    """Inverse of :func:`cv_poses_to_blender` without alignment. Returns world-to-camera R, t."""
    c2w = np.asarray(m, float) @ CV_TO_BLENDER_CAM
    r = np.swapaxes(c2w[..., :3, :3], -1, -2)
    return r, -np.einsum("...ij,...j->...i", r, c2w[..., :3, 3])


def apply_similarity(m: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return np.asarray(pts) @ m[:3, :3].T + m[:3, 3]
