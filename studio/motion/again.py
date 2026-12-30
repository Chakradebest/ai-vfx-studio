"""A second, sharper look. Points followed from frame to frame slowly slide, because small errors add up and a turning surface looks different.

Once the path is roughly known, every point can be compared directly with how it looked on a key frame, with the picture turned and
stretched the way the object has turned since. Such measurements do not add up errors, however long the clip is.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from studio.jobs.context import JobContext
from studio.motion.follow import Pictures, Tracks
from studio.motion.path import Path, Shot
from studio.tracking.solver import Solve

R = 15  # half size of a compared patch
FINE = {"winSize": (2 * R - 7, 2 * R - 7), "maxLevel": 1, "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.002), "flags": cv2.OPTFLOW_USE_INITIAL_FLOW}


def _normals(x: np.ndarray, toward: np.ndarray, k: int = 14) -> np.ndarray:
    """How the surface lies at every point, from its neighbours. toward are directions to the camera."""
    from scipy.spatial import cKDTree
    near = cKDTree(x).query(x, min(k, len(x)))[1]
    out = np.empty_like(x)
    for i, j in enumerate(near):
        q = x[j]
        d = np.linalg.norm(q - x[i], axis=1)
        w = np.exp(-((d / (np.median(d) + 1e-12)) ** 2) / 2)
        for _ in range(4):
            c = (w[:, None] * q).sum(0) / w.sum()
            _, _, v = np.linalg.svd((q - c) * np.sqrt(w)[:, None], full_matrices=False)
            off = np.abs((q - c) @ v[2])
            w = 1 / (1 + (off / (np.median(off) * 2 + 1e-12)) ** 2)
        n = v[2] if v[2] @ toward[i] > 0 else -v[2]
        # A surface seen almost edge-on would not have been a good point. Then facing the camera is the better guess.
        out[i] = n if n @ toward[i] > 0.25 else toward[i]
    return out


def keys_of(path: Path, shot: Shot, pics: Pictures, frames: np.ndarray) -> list[int]:
    """Frames that show the object from directions about 12 degrees apart, and at least every 40 frames."""
    look = np.einsum("nji,nj->ni", path.r, shot.eye - path.t)
    look /= np.linalg.norm(look, axis=1, keepdims=True)
    have = [i for i, f in enumerate(frames) if int(f) in pics.of]
    out: list[int] = []
    last = None
    for i in have:
        if last is None or i - last >= 40 or np.degrees(np.arccos(np.clip(look[i] @ look[last], -1, 1))) > 12:
            out.append(i)
            last = i
    if have and have[-1] - out[-1] > 10:
        out.append(have[-1])
    return out


def look_again(solve: Solve, shot: Shot, path: Path, tr: Tracks, pics: Pictures, frames: np.ndarray, ctx: JobContext, per_key: int = 130, slack: float = 5.0) -> tuple[Tracks, np.ndarray]:
    """New observations and first places of their points on the object."""
    ks = [solve.index(int(f)) for f in frames]
    cam = [solve.intrinsics(i) for i in ks]
    sc = pics.scale

    def see(i: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Places in the pictures (their scale, whole frame) and camera coordinates."""
        c = (x @ path.r[i].T + path.t[i]) @ shot.r[i].T + shot.t[i]
        return cam[i].project_camera(c) / sc, c

    from scipy.spatial import cKDTree
    keys = keys_of(path, shot, pics, frames)
    look = np.einsum("nji,nj->ni", path.r, shot.eye - path.t)
    frame, point, xy, places = [], [], [], []
    total = 0
    for a, key in enumerate(keys):
        ctx.check()
        ctx.progress((a + 0.5) / len(keys), f"Key frame {frames[key]}")
        x0, y0, pic, on = pics.of[int(frames[key])]
        inner = cv2.erode(on, np.ones((2 * (R // 3) + 1,) * 2, np.uint8), borderValue=0)
        gap = max(4, int(np.sqrt((inner > 127).sum() / per_key) * 0.8))
        q = cv2.goodFeaturesToTrack(pic, per_key * 2, 0.01, gap, mask=(inner > 127).astype(np.uint8) * 255, blockSize=9)
        if q is None:
            continue
        q = cv2.cornerSubPix(pic, q, (3, 3), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.01)).reshape(-1, 2) if len(q) else q.reshape(-1, 2)
        # Lines can slide along themselves. A point must have detail in every direction.
        eig = cv2.cornerEigenValsAndVecs(pic, 21, 3)
        i = np.clip(np.round(q).astype(int), 0, [pic.shape[1] - 1, pic.shape[0] - 1])
        l1, l2 = eig[i[:, 1], i[:, 0], 0], eig[i[:, 1], i[:, 0], 1]
        firm = np.minimum(l1, l2) / np.maximum(np.maximum(l1, l2), 1e-12)
        q = q[np.argsort(-(np.minimum(l1, l2) * np.sqrt(np.maximum(firm, 0))))]
        firm = firm[np.argsort(-(np.minimum(l1, l2) * np.sqrt(np.maximum(firm, 0))))]
        q = q[firm > 0.06][:per_key]
        inside = ((q > 5) & (q < [pic.shape[1] - 6, pic.shape[0] - 6])).all(1)
        q = (q[inside] + [x0, y0]).astype(np.float32)
        if len(q) < 4:
            continue
        # Their distance follows from the known points around them.
        uv, c = see(key, path.x)
        shown = np.unique(tr.point[shot.frame == key])
        if len(shown) < 6:
            continue
        d, j = cKDTree(uv[shown]).query(q, min(8, len(shown)))
        w = 1 / (d + 2.0)
        z = 1 / ((w / c[shown][j, 2]).sum(1) / w.sum(1))
        n = cam[key].undistort_normalized(cam[key].pixel_to_normalized(q * sc))
        x = ((np.concatenate([n, np.ones((len(n), 1))], 1) * z[:, None] - shot.t[key]) @ shot.r[key] - path.t[key]) @ path.r[key]
        toward = look[key] - x
        toward /= np.linalg.norm(toward, axis=1, keepdims=True)
        normal = _normals(np.concatenate([x, path.x[shown]]), np.concatenate([toward, np.repeat(toward.mean(0)[None], len(shown), 0)]))[:len(x)]
        u = np.cross(normal, np.where(np.abs(normal[:, :1]) < 0.8, [[1.0, 0, 0]], [[0, 1.0, 0]]))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.cross(normal, u)
        eps = float(np.median(z)) / cam[key].fx * sc * 4

        def stretch(i: int, x=x, u=u, v=v, eps=eps) -> tuple[np.ndarray, np.ndarray]:
            o = see(i, x)[0]
            return o, np.stack([(see(i, x + eps * u)[0] - o) / eps, (see(i, x + eps * v)[0] - o) / eps], 2)

        _, jk = stretch(key)
        inv = np.linalg.inv(jk + 1e-9 * np.eye(2))
        size = 2 * R + 1
        ref = [cv2.getRectSubPix(pic, (size, size), (float(b[0] - x0), float(b[1] - y0))) for b in q]
        mean = np.array([(r.mean(), r.std() + 1e-3) for r in ref])
        ref_n = [np.clip((r.astype(np.float32) - m) / s * 40 + 128, 0, 255).astype(np.uint8) for r, (m, s) in zip(ref, mean)]
        mid = np.float32([[[R, R]]])

        def one(i: int, x=x, normal=normal, inv=inv, ref_n=ref_n, stretch=stretch, size=size, mid=mid):
            f = int(frames[i])
            if f not in pics.of:
                return i, [], []
            fx, fy, now, m = pics.of[f]
            o, jac = stretch(i)
            to = look[i] - x
            facing = np.einsum("ij,ij->i", normal, to) / np.linalg.norm(to, axis=1)
            aff = jac @ inv
            grow = np.sqrt(np.abs(np.linalg.det(aff)))
            got, at = [], []
            for b in np.flatnonzero((facing > 0.3) & (grow > 0.45) & (grow < 2.2) & np.isfinite(o).all(1)):
                px, py = o[b, 0] - fx, o[b, 1] - fy
                if not (4 < px < now.shape[1] - 5 and 4 < py < now.shape[0] - 5) or m[int(py), int(px)] < 128:
                    continue
                t = np.array([[aff[b, 0, 0], aff[b, 0, 1], px - aff[b, 0] @ [R, R]], [aff[b, 1, 0], aff[b, 1, 1], py - aff[b, 1] @ [R, R]]])
                p = cv2.warpAffine(now, t, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
                p = np.clip((p - p.mean()) / (p.std() + 1e-3) * 40 + 128, 0, 255).astype(np.uint8)
                g, ok, _ = cv2.calcOpticalFlowPyrLK(ref_n[b], p, mid, mid.copy(), **FINE)
                d = g[0, 0] - R
                if not ok[0, 0] or np.abs(d).max() > slack:
                    continue
                e = 9
                same = cv2.matchTemplate(cv2.getRectSubPix(p, (2 * e + 1,) * 2, (float(g[0, 0, 0]), float(g[0, 0, 1]))), ref_n[b][R - e:R + e + 1, R - e:R + e + 1], cv2.TM_CCOEFF_NORMED)[0, 0]
                if same > 0.8:
                    got.append(b)
                    at.append((o[b] + aff[b] @ d) * sc)
            return i, got, at

        with ThreadPoolExecutor(6) as ex:
            for i, got, at in ex.map(one, range(max(0, key - 150), min(len(frames), key + 151))):
                if got:
                    frame.append(np.full(len(got), frames[i])), point.append(np.array(got) + total), xy.append(np.array(at))
        places.append(x)
        total += len(x)
    if not frame:
        return tr, path.x
    out = Tracks(np.concatenate(frame), np.concatenate(point), np.concatenate(xy), total)
    long = (np.bincount(out.point, minlength=total) >= 5)[out.point]
    ids = np.unique(out.point[long])
    return out.keep(long), np.concatenate(places)[ids]
