"""One surface from many distance maps: a signed distance field on the voxels near surfaces, then a mesh through its zero crossing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from studio.jobs.context import JobContext
from studio.scene.stereo import H, View, W

BITS = 21
OFF = 1 << (BITS - 1)


def pack(ijk: np.ndarray) -> np.ndarray:
    q = ijk.astype(np.int64) + OFF
    return (q[..., 0] << (2 * BITS)) | (q[..., 1] << BITS) | q[..., 2]


def unpack(key: np.ndarray) -> np.ndarray:
    m = (1 << BITS) - 1
    return np.stack([(key >> (2 * BITS)) & m, (key >> BITS) & m, key & m], -1).astype(np.int32) - OFF


def find(keys: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Position of every wanted key in the sorted keys, or -1."""
    i = np.searchsorted(keys, want)
    i[i == len(keys)] = 0
    return np.where(keys[i] == want, i, -1)


def usable(v: View, far: float, skip: np.ndarray | None) -> np.ndarray:
    """Pixels that show a surface: not too far, not the sky, not the ramp between a near and a far surface."""
    d = v.depth
    jump = cv2.morphologyEx(d, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) / d
    ok = (d < far) & (jump < 0.12)
    return ok & ~skip if skip is not None else ok


def distance_field(views: list[View], good: list[np.ndarray], voxel: float, ctx: JobContext):
    """Keys, signed distance (in voxels, positive in front of the surface) and weight of all voxels near a surface."""
    band = 3.0 * voxel

    def near(i: int) -> np.ndarray:
        v = views[i]
        rays = v.rays()[::2, ::2]
        d = v.depth[::2, ::2][..., None]
        m = good[i][::2, ::2]
        n = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
        p = (v.eye.astype(np.float32) + rays * d)[m]
        n = n[m]
        return np.unique(np.concatenate([pack(np.floor((p + n * s * voxel) / voxel)) for s in (-2.2, -1.1, 0, 1.1, 2.2)]))

    with ThreadPoolExecutor(6) as ex:
        keys = np.unique(np.concatenate(list(ex.map(near, range(len(views))))))
        # Close small gaps, because the views sample far surfaces more coarsely than the voxels.
        ijk = unpack(keys)
        keys = np.unique(np.concatenate([keys, *(pack(ijk + np.array(o)) for o in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)))]))
        ctx.check()
        xyz = (unpack(keys).astype(np.float32) + 0.5) * voxel
        total, weight = np.zeros(len(keys), np.float32), np.zeros(len(keys), np.float32)

        def look(i: int):
            v = views[i]
            uv, z = v.project(xyz)
            j = np.flatnonzero((z > 1e-6) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < W) & (uv[:, 1] < H))
            x, y = uv[j, 0].astype(np.int32), uv[j, 1].astype(np.int32)
            m = good[i][y, x]
            j, x, y = j[m], x[m], y[m]
            d = v.depth[y, x]
            s = (d - z[j]) / band
            m = s > -1
            j, s, x, y, d = j[m], np.minimum(s[m], 1), x[m], y[m], d[m]
            w = np.where(v.measured[y, x], 1.0, 0.08) / (d * d)
            return j, s.astype(np.float32), w.astype(np.float32)

        for a in range(0, len(views), 6):
            ctx.check()
            for j, s, w in ex.map(look, range(a, min(len(views), a + 6))):
                total[j] += s * w
                weight[j] += w
            ctx.progress(min(1.0, (a + 6) / len(views)), f"{len(keys):,} cells")
    return keys, np.divide(total, weight, out=np.ones_like(total), where=weight > 0) * 3, weight


def surface(keys: np.ndarray, sdf: np.ndarray, weight: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    """Surface nets: one vertex in every cell the surface passes through, one quad for every crossed edge. Returns vertices and triangles."""
    ijk = unpack(keys)
    corner = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])
    idx = np.stack([np.arange(len(keys))] + [find(keys, pack(ijk + o)) for o in corner[1:]], 1)
    full = (idx >= 0).all(1)
    idx = idx[full]
    full = full.nonzero()[0]
    known = (weight[idx] > 0).all(1)
    idx, full = idx[known], full[known]
    val = sdf[idx]
    mixed = (val.min(1) < 0) & (val.max(1) >= 0)
    val, cells = val[mixed], full[mixed]
    pos, count = np.zeros((len(val), 3), np.float32), np.zeros(len(val), np.float32)
    for a in range(8):
        for b in range(a + 1, 8):
            if np.abs(corner[a] - corner[b]).sum() == 1:
                va, vb = val[:, a], val[:, b]
                m = (va < 0) != (vb < 0)
                t = va[m] / (va[m] - vb[m])
                pos[m] += corner[a] + t[:, None] * (corner[b] - corner[a])
                count[m] += 1
    vert = (ijk[cells] + 0.5 + pos / count[:, None]) * voxel
    where = np.full(len(keys), -1, np.int64)
    where[cells] = np.arange(len(cells))
    faces = []
    eye = np.eye(3, dtype=int)
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        j = find(keys, pack(ijk + eye[a]))
        cross = (j >= 0) & ((sdf < 0) != (sdf[np.maximum(j, 0)] < 0)) & (weight > 0) & (weight[np.maximum(j, 0)] > 0)
        e = cross.nonzero()[0]
        around = [e, find(keys, pack(ijk[e] - eye[b])), find(keys, pack(ijk[e] - eye[b] - eye[c])), find(keys, pack(ijk[e] - eye[c]))]
        q = np.stack([np.where(x >= 0, where[np.maximum(x, 0)], -1) for x in around], 1)
        ok = (q >= 0).all(1)
        q, flip = q[ok], sdf[e[ok]] < 0
        q[~flip] = q[~flip][:, ::-1]
        faces.append(q)
    q = np.concatenate(faces)
    return vert.astype(np.float32), np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]).astype(np.int32)


def edges_of(faces: np.ndarray) -> np.ndarray:
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    n = int(e.max()) + 1 if len(e) else 1
    k = np.unique(e[:, 0].astype(np.int64) * n + e[:, 1])
    return np.stack([k // n, k % n], 1)


def tidy(vert: np.ndarray, faces: np.ndarray, voxel: float, rounds: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Drop floating crumbs and smooth the voxel steps without shrinking the shape."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if not len(faces):
        return vert, faces
    e = edges_of(faces)
    n = len(vert)
    m = coo_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 1])), (n, n)).tocsr()
    m = m + m.T
    k, lab = connected_components(m, directed=False)
    big = np.bincount(lab, minlength=k) >= max(60, 0.0002 * n)
    keep = big[lab]
    new = np.cumsum(keep) - 1
    faces = new[faces[keep[faces[:, 0]]]].astype(np.int32)
    vert, m = vert[keep], m[keep][:, keep]
    deg = np.maximum(np.asarray(m.sum(1)).ravel(), 1)[:, None]
    p = vert.astype(np.float32)
    for i in range(rounds):  # alternating steps in and out keep the volume
        p = p + (0.5 if i % 2 == 0 else -0.52) * (m @ p / deg - p)
    step = p - vert
    far = np.linalg.norm(step, axis=1, keepdims=True)
    return (vert + step * np.minimum(1, voxel / np.maximum(far, 1e-9))).astype(np.float32), faces


def normals(vert: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit normal and area of every triangle."""
    a, b, c = (vert[faces[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    size = np.linalg.norm(n, axis=1)
    return n / np.maximum(size, 1e-12)[:, None], size / 2
