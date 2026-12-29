"""The shape of a moving object, measured from all sides it showed: a textured shell of what was filmed, and a closed body for physics."""

from __future__ import annotations

from pathlib import Path as File

import cv2
import numpy as np

from studio.depth.align import fit_frame
from studio.depth.estimator import model_size, open_model, prepare
from studio.jobs.context import JobContext
from studio.media.stream import FrameStream, fit_size
from studio.motion.follow import Tracks, box_of
from studio.motion.path import Path, Shot
from studio.scene import fuse, stereo
from studio.scene.stereo import H, View, W
from studio.tracking.solver import Solve


def choose(shot: Shot, path: Path, frames: np.ndarray, boxes: dict, most: int = 16) -> list[int]:
    """Frames that together show the object from as many sides as possible, near and complete ones first."""
    look = np.einsum("nji,nj->ni", path.r, shot.eye - path.t)
    away = np.linalg.norm(look, axis=1)
    look = look / away[:, None]
    seen = np.bincount(shot.frame, minlength=len(frames))
    have = np.array([i for i, f in enumerate(frames) if int(f) in boxes and seen[i] >= 6])
    if not len(have):
        return []
    q = shot.f[have] / away[have]
    q = q / q.max() * np.where([boxes[int(frames[i])][1] for i in have], 0.5, 1.0)  # cut off by the edge of the picture
    out = [int(have[int(np.argmax(q))])]
    while len(out) < min(most, len(have)):
        turn = np.degrees(np.arccos(np.clip(look[have] @ look[out].T, -1, 1))).min(1)
        gap = np.abs(have[:, None] - np.array(out)[None]).min(1)
        score = q * (np.minimum(turn / 4, 3) + np.minimum(gap / 12, 1) * 0.5) * (gap > 1)
        i = int(np.argmax(score))
        if score[i] < 0.15:
            break
        out.append(int(have[i]))
    return sorted(out)


def views_of(info: dict, pts, solve: Solve, shot: Shot, path: Path, tr: Tracks, frames: np.ndarray, mask_of, ids: list[int], folder: File, model: str, ctx: JobContext):
    """Pictures cut out around the object, with the camera as seen from the object."""
    w, h = info["width"], info["height"]
    mw, mh = model_size(W, H, 518)
    net = open_model(model, mw, mh, 1)
    views, guides, on = [], [], []
    folder.mkdir(parents=True, exist_ok=True)
    for n, i in enumerate(ids):
        ctx.check()
        ctx.progress((n + 1) / len(ids), f"View {n + 1} of {len(ids)}")
        f = int(frames[i])
        k = solve.intrinsics(solve.index(f))
        m = mask_of(f)
        size = (w, h) if w > 1920 else fit_size(w, h, 1920)
        rgb = next(iter(FrameStream(info, pts, f, f, 1, size, "rgb24", queue_size=1)))[1]
        b = box_of(m) * w / m.shape[1]
        c = k.undistort_normalized(k.pixel_to_normalized(np.array([[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]], float)))
        lo, hi = c.min(0), c.max(0)
        mid, reach = (lo + hi) / 2, np.maximum((hi - lo) * 1.3, 1e-6)
        fx = min(W / reach[0], H / reach[1])
        cam = np.array([[fx, 0, W / 2 - fx * mid[0]], [0, fx, H / 2 - fx * mid[1]], [0, 0, 1.0]])
        x, y = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        uv = k.normalized_to_pixel(k.distort_normalized(np.stack([(x - cam[0, 2]) / fx, (y - cam[1, 2]) / fx], -1).reshape(-1, 2))).reshape(H, W, 2)

        def cut(img, uv=uv):
            g = (uv * img.shape[1] / w - 0.5).astype(np.float32)
            return cv2.remap(img, g[..., 0], g[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        pic = cut(rgb)
        v = View(f, cam, shot.r[i] @ path.r[i], shot.r[i] @ path.t[i] + shot.t[i], pic)
        cv2.imencode(".jpg", cv2.cvtColor(pic, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(folder / f"{f:06d}.jpg")
        inside = cut(m) > 127
        inside &= (uv >= 1).all(-1) & (uv[..., 0] < w - 1) & (uv[..., 1] < h - 1)
        o = tr.point[shot.frame == i]
        q, z = v.project(path.x[o])
        d = net(pixel_values=prepare(cv2.resize(pic, (mw, mh), interpolation=cv2.INTER_AREA)[None]))["predicted_depth"][0].astype(np.float32)
        ok = (z > 0) & (q >= 0).all(1) & (q[:, 0] < W) & (q[:, 1] < H)
        fit = fit_frame(d, q[ok], z[ok].astype(float), W, H)
        dist = float(np.median(z[ok])) if ok.any() else float(np.linalg.norm(v.eye))
        if fit is None or fit[2] > 0.1:
            guides.append(np.full((H, W), dist, np.float32))
        else:
            size_o = float(np.ptp(path.x, axis=0).max())
            inv = cv2.resize(d, (W, H), interpolation=cv2.INTER_LINEAR) * fit[0] + fit[1]
            guides.append(np.clip(1 / np.maximum(inv, 1e-9), max(dist - size_o, dist * 0.3), dist + size_o).astype(np.float32))
        views.append(v)
        on.append(inside)
    return views, guides, on


def shell(views: list[View], guides: list[np.ndarray], on: list[np.ndarray], x: np.ndarray, ctx: JobContext):
    """Surface through what was seen: vertices, triangles, and the size of a cell."""
    stereo.partners(views, x)
    stereo.measure_all(views, guides, x, ctx)
    lo, hi = np.percentile(x, 2, axis=0), np.percentile(x, 98, axis=0)
    size = float(np.linalg.norm(hi - lo))
    voxel = size / 110
    good = []
    for v, m in zip(views, on):
        g = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        p = v.points()
        g &= fuse.usable(v, 1e9, None) & ((p > lo - 0.5 * size) & (p < hi + 0.5 * size)).all(-1)
        good.append(g)
        v.passing = ~m
    keys, sdf, weight = fuse.distance_field(views, good, voxel, ctx)
    vert, faces = fuse.surface(keys, sdf, weight, voxel)
    if len(faces) < 60:
        return None
    vert, faces = fuse.tidy(vert, faces, voxel, 8)
    return (vert, faces, voxel) if len(faces) >= 60 else None


def _flat_box(p: np.ndarray, up: np.ndarray, bottom: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The smallest upright box around points: axes as columns, low and high corner, and how far points lie from its sides."""
    a = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.8 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    q = np.stack([p @ a, p @ b], 1).astype(np.float32)
    best = None
    for t in np.radians(np.arange(0, 90, 0.5)):
        c, s = np.cos(t), np.sin(t)
        r = q @ np.array([[c, -s], [s, c]], np.float32)
        lo, hi = np.percentile(r, 1.0, axis=0), np.percentile(r, 99.0, axis=0)
        edge = np.minimum(np.abs(r - lo), np.abs(hi - r)).min(1)
        cost = float(np.minimum(edge, 0.1 * float((hi - lo).max())).mean()) * 4 + float((hi - lo).sum()) * 0.25
        if best is None or cost < best[0]:
            best = cost, t, lo, hi
    _, t, lo, hi = best
    ax = np.stack([a * np.cos(t) + b * np.sin(t), -a * np.sin(t) + b * np.cos(t), up], 1)
    z = p @ up
    lo, hi = np.r_[lo, min(bottom, np.percentile(z, 1))], np.r_[hi, np.percentile(z, 98.5)]
    q = p @ ax
    return ax, lo, hi, np.minimum(np.abs(q - lo), np.abs(hi - q)).min(1)


def body(p: np.ndarray, up: np.ndarray, bottom: float) -> dict:
    """A closed body around the seen surface, down to where the object stands. A box where the object is one, otherwise its hull."""
    from scipy.spatial import ConvexHull
    rng = np.random.default_rng(0)
    p = p[rng.choice(len(p), min(len(p), 20000), replace=False)].astype(float)
    ax, lo, hi, off = _flat_box(p, up, bottom)
    size = hi - lo
    near = float((off < 0.05 * size.max()).mean())
    if near > 0.9:
        c = np.array([[lo[0] if i & 1 == 0 else hi[0], lo[1] if i & 2 == 0 else hi[1], lo[2] if i & 4 == 0 else hi[2]] for i in range(8)]) @ ax.T
        f = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]])
        return {"kind": "box", "vertices": c, "faces": f, "axes": ax, "lo": lo, "hi": hi, "near": near}
    z = p @ up
    foot = p[z < np.percentile(z, 45)]  # it goes on to the ground below what was seen
    q = np.concatenate([p, foot - (foot @ up - bottom)[:, None] * up])
    h = ConvexHull(q)
    used, f = np.unique(h.simplices, return_inverse=True)
    f = f.reshape(-1, 3)
    v = q[used]
    mid = v.mean(0)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    flip = np.einsum("ij,ij->i", n, v[f[:, 0]] - mid) < 0
    f[flip] = f[flip][:, ::-1]
    return {"kind": "hull", "vertices": v, "faces": f, "axes": ax, "lo": lo, "hi": hi, "near": near}
