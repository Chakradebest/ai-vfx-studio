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


def _up_direction(r_wc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best guess of up, and the mean direction to the right.

    Cameras look up and down far more than they lean sideways, so their right axes are nearly level. When the camera turns, those
    axes alone fix the vertical, however far down it looks. When it does not, the picture's own vertical decides.
    """
    seen = -r_wc[:, 1].mean(0)
    seen /= np.linalg.norm(seen)
    x = r_wc[:, 0]
    m = x.T @ x / len(x) + 0.004 * (np.eye(3) - np.outer(seen, seen))
    up = np.linalg.eigh(m)[1][:, 0]
    right = x.mean(0)
    return (up if up @ seen > 0 else -up), right / max(np.linalg.norm(right), 1e-9)


def find_floor(r_wc: np.ndarray, centers: np.ndarray, xyz: np.ndarray, conf: np.ndarray):
    """The floor as (normal, offset, inliers), or None.

    A floor is level, below every camera, holds a fair share of the points, and has almost nothing beneath it. The last rule
    tells it apart from tables and roofs, and lets it be found when only a strip of it is in view.
    """
    use = xyz[conf >= np.quantile(conf, 0.15)] if len(xyz) > 50 else xyz
    if len(use) < 40:
        return None
    up, right = _up_direction(r_wc)
    mid = centers[len(centers) // 2]
    dist = float(np.median(np.linalg.norm(use - mid, axis=1)))
    # Points far beyond the scene are uncertain and would only add noise.
    use = use[np.linalg.norm(use - mid, axis=1) < 6 * dist]
    turns = float(np.linalg.svd(r_wc[:, 0], compute_uv=False)[1] / np.sqrt(len(r_wc)))  # how well the right axes fix the vertical
    limit = 12.0 if turns > 0.12 else 30.0
    rng = np.random.default_rng(0)
    # The floor is low, and may hold only a few of the points, so low points are tried far more often.
    low = np.argsort(use @ up)
    tri = np.concatenate([use[low[rng.integers(0, max(12, int(share * len(use))), (3000, 3))]] for share in (0.06, 0.2, 1.0)])
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-9 * dist**2
    n, tri = n[ok] / ln[ok, None], tri[ok]
    n = np.where((n @ up)[:, None] < 0, -n, n)
    ok = (n @ up > np.cos(np.radians(limit))) & (np.abs(n @ right) < np.sin(np.radians(12)))
    n, tri = n[ok], tri[ok]
    if not len(n):
        return None
    d = -np.einsum("ij,ij->i", n, tri[:, 0])
    thr = 0.010 * dist
    best, top = None, 0.0
    for k in range(0, len(n), 500):
        h = use @ n[k:k + 500].T + d[k:k + 500]
        # Exact fits count more than near ones, so the foot of a wall cannot tilt the plane.
        on, under = (1 / (1 + (h / (0.15 * thr)) ** 2) * (np.abs(h) < thr)).sum(0), (h < -3 * thr).sum(0)
        above = (centers @ n[k:k + 500].T + d[k:k + 500]).min(0) > 2 * thr
        score = np.where(above, (on - 3.0 * under) * (n[k:k + 500] @ up) ** 2, -1)
        j = int(np.argmax(score))
        if score[j] > top:
            best, top = (n[k + j], d[k + j]), float(score[j])
    if best is None:
        return None
    nn, dd = best
    # Refine with weights that fade out, so points on objects standing on the floor do not lift it.
    w = np.abs(use @ nn + dd) < 0.4 * thr
    for _ in range(12):
        if w.sum() < 12:
            return None
        p, sigma = use[w], max(1.5 * float(np.median(np.abs(use[w] @ nn + dd))), 1e-9)
        g = 1 / (1 + ((p @ nn + dd) / sigma) ** 2) ** 2
        c = (g[:, None] * p).sum(0) / g.sum()
        v = np.linalg.svd((p - c) * np.sqrt(g)[:, None], full_matrices=False)[2][2]
        nn = v if v @ nn > 0 else -v
        dd = -float(nn @ c)
        w = np.abs(use @ nn + dd) < max(3 * sigma, 0.1 * thr)
    h = use @ nn + dd
    on = np.abs(h) < thr
    # A floor is a thin layer. The feet of walls also lie near a level plane, but spread evenly upward.
    thin = (np.abs(h) < 0.3 * thr).sum() > 0.55 * on.sum()
    dense = on.sum() > 1.6 * ((h > thr) & (h < 4 * thr)).sum()
    if not (thin or dense):
        return None
    under = (use @ nn + dd < -3 * thr).mean()
    spread = np.linalg.svd(use[on] - use[on].mean(0), compute_uv=False)[1] / np.sqrt(max(1, on.sum())) if on.sum() > 3 else 0
    if on.sum() < max(20, 0.02 * len(use)) or under > 0.04 or spread < 0.04 * dist or (centers @ nn + dd).min() <= 0 or nn @ up < np.cos(np.radians(limit + 5)):
        return None
    return nn, dd, on


def auto_align(r_wc: np.ndarray, centers: np.ndarray, xyz: np.ndarray, conf: np.ndarray, kind: str = "free"):
    """Guess up, ground, origin and a practical scale. Returns (4x4, info)."""
    up, _ = _up_direction(r_wc)
    mid = len(r_wc) // 2
    forward = r_wc[mid, 2]
    if kind != "free" and kind != "zoom":
        rot = _frame_from_up(up, forward)
        return similarity_matrix(1.0, rot, np.array([0, 0, 1.6]) - rot @ centers[mid]), \
            {"ground": False, "note": "Tripod shot: position and scale are not measurable."}
    good = xyz[conf >= np.quantile(conf, 0.3)] if len(xyz) > 50 else xyz
    dist = float(np.median(np.linalg.norm(good - centers[mid], axis=1)))
    floor = find_floor(r_wc, centers, xyz, conf)
    if floor:
        n, d, _ = floor
        heights = centers @ n + d
        # A hand-held camera stays near one height. One that climbs a lot, or looks down from far above, flies.
        flies = np.ptp(heights) > 0.45 * np.median(heights) and np.ptp(heights) > 0.15 * dist
        assumed = 30.0 if flies else 1.6
        scale = assumed / float(np.median(heights))
        rot = _frame_from_up(n, forward)
        look = centers[mid] + forward * dist
        origin = look - (look @ n + d) * n
        note = f"Scale assumes the camera was {assumed:g} m above the detected floor. Set a known distance for real scale."
    else:
        rot = _frame_from_up(up, forward)
        scale = 6 / dist
        origin = centers[mid] + forward * dist
        origin = origin - ((origin - np.median(good, 0)) @ up) * up
        low = np.quantile((good - origin) @ up, 0.03)
        origin = origin + low * up
        note = "No floor was detected. Scale is arbitrary."
    return similarity_matrix(scale, rot, -scale * rot @ origin), {"ground": floor is not None, "note": note}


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
