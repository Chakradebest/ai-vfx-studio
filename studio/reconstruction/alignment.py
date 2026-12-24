"""Place the solved scene in a usable world: Z up, a ground plane, an origin and a scale.

The solver world has an arbitrary position, rotation and scale. The alignment is a 4x4 similarity from it to
the scene world that Blender sees. Changing it never changes the solve.
"""

from __future__ import annotations

import numpy as np

from studio.core.errors import StudioError
from studio.core.transforms import apply_similarity, decompose_similarity, similarity_matrix


def _frame_from_up(up: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """Rotation whose rows are the new axes: Z along up, Y along the horizontal part of forward."""
    z = up / np.linalg.norm(up)
    y = forward - (forward @ z) * z
    if np.linalg.norm(y) < 1e-6:
        y = np.cross(z, [1.0, 0, 0])
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z])


def fit_plane(p: np.ndarray, threshold: float, normal: np.ndarray | None = None, max_angle: float = 25.0,
              iterations: int = 600, seed: int = 0):
    """RANSAC plane n.x + d = 0. Returns (n, d, inlier mask) or None. ``normal`` restricts the direction."""
    if len(p) < 3:
        return None
    rng = np.random.default_rng(seed)
    best = None
    tri = p[rng.integers(0, len(p), (iterations, 3))]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1)
    n = n[ln > 1e-12] / ln[ln > 1e-12, None]
    tri = tri[ln > 1e-12]
    if normal is not None:
        c = n @ normal
        n = np.where(c[:, None] < 0, -n, n)
        m = np.abs(c) > np.cos(np.radians(max_angle))
        n, tri = n[m], tri[m]
    if not len(n):
        return None
    d = -np.einsum("ij,ij->i", n, tri[:, 0])
    count = (np.abs(p @ n.T + d) < threshold).sum(0)
    j = int(np.argmax(count))
    best = np.abs(p @ n[j] + d[j]) < threshold
    nn, dd = n[j], d[j]
    for _ in range(3):
        if best.sum() < 3:
            return None
        c = p[best].mean(0)
        v = np.linalg.svd(p[best] - c, full_matrices=False)[2][2]
        nn = v if v @ nn > 0 else -v
        dd = -nn @ c
        best = np.abs(p @ nn + dd) < threshold
    return nn, float(dd), best


def auto_align(r_wc: np.ndarray, centers: np.ndarray, xyz: np.ndarray, conf: np.ndarray, kind: str = "free"):
    """Guess up, ground, origin and a practical scale. Returns (4x4, info)."""
    up = -r_wc[:, 1].mean(0)  # image y points down
    up /= np.linalg.norm(up)
    mid = len(r_wc) // 2
    forward = r_wc[mid, 2]
    if kind != "free" and kind != "zoom":
        rot = _frame_from_up(up, forward)
        return similarity_matrix(1.0, rot, np.array([0, 0, 1.6]) - rot @ centers[mid]), \
            {"ground": False, "note": "Tripod shot: position and scale are not measurable."}
    good = xyz[conf >= np.quantile(conf, 0.3)] if len(xyz) > 50 else xyz
    dist = float(np.median(np.linalg.norm(good - centers[mid], axis=1)))
    # A floor is a well populated plane, roughly level, below every camera.
    height = (centers - centers.mean(0)) @ up
    below = good[(good - centers.mean(0)) @ up < height.min() - 0.02 * dist]
    plane = fit_plane(below, 0.012 * dist, up) if len(below) > 40 else None
    ground = plane is not None and plane[2].sum() > max(40, 0.12 * len(good))
    if ground:
        n, d, _ = plane
        cam_h = float(centers[mid] @ n + d)
        scale = 1.6 / cam_h if cam_h > 0 else 6 / dist
        rot = _frame_from_up(n, forward)
        look = centers[mid] + forward * dist
        origin = look - (look @ n + d) * n
        note = "Scale assumes the camera was 1.6 m above the detected floor. Set a known distance for real scale."
    else:
        rot = _frame_from_up(up, forward)
        scale = 6 / dist
        origin = centers[mid] + forward * dist
        origin = origin - ((origin - np.median(good, 0)) @ up) * up
        low = np.quantile((good - origin) @ up, 0.03)
        origin = origin + low * up
        note = "No floor was detected. Scale is arbitrary."
    return similarity_matrix(scale, rot, -scale * rot @ origin), {"ground": bool(ground), "note": note}


def set_ground(m: np.ndarray, pts: np.ndarray, above: np.ndarray) -> np.ndarray:
    """Make three or more points (scene coordinates) lie on Z = 0, keeping scale. ``above`` is a camera position."""
    pts = np.asarray(pts, float)
    c = pts.mean(0)
    _, sv, vt = np.linalg.svd(pts - c)
    if len(pts) < 3 or sv[1] < 1e-3 * max(sv[0], 1e-9):
        raise StudioError("ground_points", "These points lie on one line.", "Pick at least three points spread over the floor.")
    n = vt[2] if (above - c) @ vt[2] > 0 else -vt[2]
    rot = _frame_from_up(n, np.array([0, 1.0, 0]))
    t = -rot @ c
    t[:2] += c[:2]
    return similarity_matrix(1.0, rot, t) @ m


def set_origin(m: np.ndarray, p: np.ndarray, keep_height: bool = False) -> np.ndarray:
    t = -np.asarray(p, float)
    if keep_height:
        t[2] = 0
    return similarity_matrix(1.0, np.eye(3), t) @ m


def set_distance(m: np.ndarray, a: np.ndarray, b: np.ndarray, distance: float) -> np.ndarray:
    """Scale about the origin so that two points are the given distance apart."""
    cur = float(np.linalg.norm(np.asarray(a) - np.asarray(b)))
    if cur < 1e-9 or distance <= 0:
        raise StudioError("scale_points", "Pick two different points and enter a distance above zero.")
    return similarity_matrix(distance / cur, np.eye(3), np.zeros(3)) @ m


def rotate_z(m: np.ndarray, degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    r = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    return similarity_matrix(1.0, r, np.zeros(3)) @ m


__all__ = ["apply_similarity", "auto_align", "decompose_similarity", "fit_plane", "rotate_z", "set_distance", "set_ground", "set_origin"]
