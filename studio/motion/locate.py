"""From masks to a path: which rule fits an object (on the ground or free), how large it is, and how sure that is."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from studio.core.errors import StudioError
from studio.depth.align import fit_frame, sample
from studio.depth.estimator import model_size, open_model, prepare
from studio.jobs.context import JobContext
from studio.media.stream import FrameStream, fit_size
from studio.motion import path as paths
from studio.motion.again import look_again
from studio.motion.follow import Pictures, Tracks, box_of
from studio.scene.stereo import scene_cameras
from studio.tracking.solver import Solve


def ground_of(solve: Solve, alignment: np.ndarray, model: tuple[dict, dict] | None, floor: bool) -> Callable | None:
    """Height of the ground at places on the map. From the reconstructed scene when there is one, otherwise the floor of the solve."""
    if model is not None:
        from studio.scene.objects import SPREAD
        a, meta = model
        want = [e["index"] for e in meta["objects"] if e["kind"] in SPREAD - {"ceiling", "hill"} or e.get("guessed")]
        v = a["vertices"][np.unique(a["faces"][np.isin(a["owner"], want)])]
        if len(v) > 500:
            from scipy.spatial import cKDTree
            v = v[:: max(1, len(v) // 120_000)]
            tree = cKDTree(v[:, :2])

            def height(xy: np.ndarray) -> np.ndarray:
                z = np.median(v[tree.query(xy, 40)[1], 2], axis=1)
                if floor:  # a level floor is known more exactly from the solved points than from the surface
                    k = np.clip((np.abs(z) / meta["voxel"] - 2) / 3, 0, 1)
                    z = z * k * k * (3 - 2 * k)
                return z
            return height
    return (lambda xy: np.zeros(len(xy))) if floor else None


def pinhole(solve: Solve, f: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Source pixels as places in a picture at distance 1, without lens distortion."""
    out = np.empty_like(uv, dtype=float)
    zoom = bool(solve.meta.get("zoom"))
    if not zoom:
        k = solve.intrinsics(0)
        return k.undistort_normalized(k.pixel_to_normalized(uv))
    for i in np.unique(f):
        k = solve.intrinsics(int(i))
        out[f == i] = k.undistort_normalized(k.pixel_to_normalized(uv[f == i]))
    return out


def shot_of(solve: Solve, alignment: np.ndarray, frames: np.ndarray, tr: Tracks) -> paths.Shot:
    r, t, _, _ = scene_cameras(solve, alignment)
    i = np.array([solve.index(int(f)) for f in frames])
    at = np.searchsorted(frames, tr.frame)
    return paths.Shot(r[i], t[i], np.array([solve.intrinsics(int(j)).fx for j in i]), at, tr.point, pinhole(solve, i[at], tr.xy))


class Depths:
    """The depth model on a few frames, fitted to the solved points of the scene around the object."""

    def __init__(self, info: dict, pts, solve: Solve, alignment: np.ndarray, frames: np.ndarray, model: str, mask_of, ctx: JobContext):
        w, h = info["width"], info["height"]
        unit = scene_cameras(solve, alignment)[3]
        mw, mh = model_size(w, h, 518)
        net = open_model(model, mw, mh, 1)
        self.w, self.h, self.maps, self.rgb = w, h, {}, {}
        for n, f in enumerate(frames):
            ctx.check()
            ctx.progress((n + 1) / len(frames), f"Frame {f}")
            rgb = next(iter(FrameStream(info, pts, int(f), int(f), 1, fit_size(w, h, 1920), "rgb24", queue_size=1)))[1]
            d = net(pixel_values=prepare(cv2.resize(rgb, (mw, mh), interpolation=cv2.INTER_AREA)[None]))["predicted_depth"][0].astype(np.float32)
            i = solve.index(int(f))
            uv, z = solve.project(i)
            ok = (z > 0) & np.isfinite(uv).all(1) & (solve.conf >= 0.2)
            q = np.nan_to_num(uv, nan=-1)
            ok &= (q >= 0).all(1) & (q[:, 0] < w) & (q[:, 1] < h)
            m = mask_of(int(f))
            if m is not None:  # the object itself does not stand where the solve thinks
                ok[ok] &= sample(cv2.dilate(m, np.ones((9, 9), np.uint8)), uv[ok], w, h) < 100
            fit = fit_frame(d, uv[ok], z[ok] * unit, w, h)
            if fit is not None:
                self.maps[int(f)] = d, fit

    def at(self, f: int, uv: np.ndarray) -> np.ndarray:
        d, (a, b, _) = self.maps[f]
        inv = a * sample(d, uv, self.w, self.h) + b
        return np.where(inv > 1e-9, 1 / np.maximum(inv, 1e-9), np.nan)


def touch(solve: Solve, s: paths.Shot, p: paths.Path, tr: Tracks, frames: np.ndarray, deep: Depths, mask_of, ground: Callable, info: dict) -> tuple[float, float, int] | None:
    """How much larger the object has to be so that its lowest edge touches the ground: factor, uncertainty, frames used."""
    out = []
    w, h = info["width"], info["height"]
    for f in deep.maps:
        i = int(np.searchsorted(frames, f))
        m = mask_of(f)
        b = None if m is None else box_of(m)
        o = np.flatnonzero(s.frame == i)
        if b is None or len(o) < 6:
            continue
        mh, mw = m.shape
        if b[3] >= mh - 2:  # its foot is outside the picture
            continue
        ys, xs = np.nonzero(m[b[1]:b[3], b[0]:b[2]] > 127)
        ys, xs = ys + b[1] + 0.5, xs + b[0] + 0.5
        k = solve.index(f)
        down = -s.r[i][:, 2]  # scene down as seen by the camera
        c = np.array([xs.mean(), ys.mean()])
        n0 = pinhole(solve, np.array([k]), (c * w / mw)[None])[0]
        v = np.array([down[0] - n0[0] * down[2], down[1] - n0[1] * down[2]])
        if np.linalg.norm(v) < 0.15:  # seen from straight above, it has no visible foot
            continue
        v /= np.linalg.norm(v)
        far = xs * v[0] + ys * v[1]
        side = -xs * v[1] + ys * v[0]
        # The lowest place of every column. The lowest of those stand on the ground, others may hang above it, like the belly of a car.
        lo = side.min()
        col = (side - lo).astype(int)
        foot = np.full(col.max() + 1, -np.inf)
        np.maximum.at(foot, col, far)
        at = np.flatnonzero(np.isfinite(foot))
        pick = at[foot[at] >= np.quantile(foot[at], 0.85)]
        q = np.stack([foot[pick] * v[0] - (lo + pick + 0.5) * v[1], foot[pick] * v[1] + (lo + pick + 0.5) * v[0]], 1)
        q = (q - 1.0 * v) * w / mw
        n = pinhole(solve, np.full(len(q), k), q)
        ray = np.concatenate([n, np.ones((len(n), 1))], 1) @ s.r[i]
        eye = -s.r[i].T @ s.t[i]
        z = np.full(len(n), np.linalg.norm(p.t[i] - eye))
        for _ in range(25):
            g = ground(eye[:2] + ray[:, :2] * z[:, None])
            z = np.where(ray[:, 2] < -1e-3, (g - eye[2]) / np.minimum(ray[:, 2], -1e-3), np.nan)
            if not np.isfinite(z).any():
                break
            z = np.where(np.isfinite(z), z, np.nanmedian(z))
        if not np.isfinite(z).all() or (z <= 0).any():
            continue
        # How far away the path puts the same places: its own points, continued with the shape the depth model sees.
        zp = ((np.einsum("ij,nj->ni", p.r[i], p.x[s.point[o]]) + p.t[i]) @ s.r[i].T + s.t[i])[:, 2]
        zm = deep.at(f, tr.xy[o])
        ok = np.isfinite(zm) & (paths.errors(s, p)[o] < 4)
        if ok.sum() < 6:
            continue
        near = zp[ok] * deep.at(f, q)[:, None] / zm[ok]
        weight = 1 / (np.linalg.norm(q[:, None] - tr.xy[o][ok][None], axis=2) + 0.03 * (b[2] - b[0]) * w / mw)
        zq = (near * weight).sum(1) / weight.sum(1)
        out.append(np.nanmedian(z / zq))
    out = np.array([x for x in out if np.isfinite(x)])
    if len(out) < 3:
        return None
    mid = float(np.median(out))
    return mid, float(1.4826 * np.median(np.abs(out / mid - 1)) + 0.002), len(out)


def locate(info: dict, solve: Solve, alignment: np.ndarray, tr: Tracks, pics: Pictures, frames: np.ndarray, deep: Depths, mask_of, ground: Callable | None,
           ctx: JobContext, stands: str = "auto") -> dict:
    """The best path and what is known about it. stands: auto, ground or free."""
    if tr.count < 8:
        raise StudioError("few_features", "Too few points could be followed on this object.", "Choose an object that is larger in the picture or has more visible detail.")
    s = shot_of(solve, alignment, frames, tr)
    nf, nx = len(frames), tr.count
    fr = np.array(sorted(deep.maps))
    at = np.searchsorted(frames, fr)

    def distance(i: int, n: np.ndarray) -> np.ndarray:
        k = solve.intrinsics(solve.index(int(frames[i])))
        return deep.at(int(frames[i]), k.normalized_to_pixel(k.distort_normalized(n)))

    p = paths.begin(s, nf, nx, distance, at)
    if p is None:
        raise StudioError("object_lost", "The object could not be followed.", "Draw the box on a frame where it is large and fully visible.")

    def shrink(p: paths.Path, limit: float) -> paths.Path:
        """Leave out points that never fit, such as reflections and pieces of the background."""
        nonlocal s, tr
        e = paths.errors(s, p)
        ok = np.isfinite(p.x[s.point]).all(1)
        mean = np.bincount(s.point[ok], np.minimum(e[ok], 50), len(p.x)) / np.maximum(np.bincount(s.point[ok], minlength=len(p.x)), 1)
        on = ok & (mean[s.point] < limit) & (e < 4 * limit)
        on &= (np.bincount(s.point[on], minlength=len(p.x)) >= 4)[s.point]
        ids = np.unique(s.point[on])
        tr = tr.keep(on)
        s = shot_of(solve, alignment, frames, tr)
        return paths.Path(p.r, p.t, p.x[ids])

    px = info["width"] / 1920
    p = shrink(p, 12 * px)
    if tr.count < 8:
        raise StudioError("object_lost", "The object could not be followed.", "Draw the box on a frame where it is large and fully visible.")
    mid = np.median(p.x, axis=0)
    p = paths.Path(p.r, p.t + p.r @ mid, p.x - mid)

    def shape() -> tuple:
        o = np.flatnonzero(np.isin(s.frame, at))
        z = np.concatenate([deep.at(int(frames[i]), tr.xy[o][s.frame[o] == i]) for i in np.unique(s.frame[o])]) if len(o) else np.zeros(0)
        order = np.argsort(s.frame[o], kind="stable")
        o = o[order]
        ok = np.isfinite(z)
        return o[ok], z[ok], 0.04

    ctx.progress(0.2, "First path")
    p = paths.refine(s, p, paths.Rules(pixel=0.8 * px, depth=shape()), 14)
    p = shrink(p, 4 * px)
    p = paths.refine(s, p, paths.Rules(pixel=0.5 * px, depth=shape()), 14)
    p = shrink(p, 2.5 * px)
    free = paths.refine(s, p, paths.Rules(pixel=0.4 * px, depth=shape()), 14)
    for slack, limit in ((7.0, 2.0), (3.0, 1.2)):
        t2, x2 = look_again(solve, s, free, tr, pics, frames, ctx, slack=slack)
        if t2.count < 12:  # too small or too smooth for it
            break
        tr, s, p = t2, shot_of(solve, alignment, frames, t2), paths.Path(free.r, free.t, x2)
        p = paths.refine(s, p, paths.Rules(pixel=0.3 * px, depth=shape()), 14)
        p = shrink(p, limit * px)
        free = paths.refine(s, p, paths.Rules(pixel=0.2 * px, depth=shape()), 14)
    ctx.progress(0.5, "Size and ground")
    loose = float(np.median(paths.errors(s, free)))
    size, unsure = paths.steady(s, free)
    how, foot = "movement", None
    if ground is not None and stands != "free":
        foot = touch(solve, s, free, tr, frames, deep, mask_of, ground, info)
    facts = {"steady": [size, unsure], "touch": foot, "free_px": loose / px}
    best, mode = None, "free"
    if foot is not None and (foot[1] < 0.06 or stands == "ground"):
        k = foot[0]
        q = paths.rescale(s, free, k)
        # Which way is up on the object: as it stands on most frames.
        up = np.median(np.einsum("nji,j->ni", q.r, paths.UP), axis=0)
        up /= np.linalg.norm(up)
        tilt = np.degrees(np.arccos(np.clip((q.r @ up)[:, 2], -1, 1)))
        high = q.t[:, 2] - ground(q.t[:, :2])
        near = float(np.median(np.linalg.norm(q.t - s.eye, axis=1)) / np.median(s.f))
        rules = paths.Rules(pixel=0.4 * px, ground=ground, height=float(np.median(high)), level=np.radians(0.25), upright=up)
        q = paths.refine(s, q, rules, 16)
        tight = float(np.median(paths.errors(s, q)))
        facts |= {"ground_px": tight / px, "tilt": float(np.percentile(tilt, 90)), "rise_px": float(np.percentile(np.abs(high - np.median(high)), 90) / near)}
        if stands == "ground" or tight < 1.3 * loose + 0.12 * px:
            best, mode, how, unsure = q, "ground", "ground", foot[1]
    if best is None:
        if foot is not None and foot[1] < unsure:
            size, unsure, how = foot[0], foot[1], "ground"
        elif unsure > 0.12:  # the movement says little, so the depth model has the last word
            size, unsure, how = 1.0, 0.1, "depth"
        best = paths.rescale(s, free, size)
        best = paths.refine(s, best, paths.Rules(pixel=0.4 * px), 8)
    calm = paths.still(s, best)
    best = paths.rest(s, best)
    e = paths.errors(s, best)
    facts |= {"mode": mode, "size_from": how, "size_unsure": unsure, "error_px": float(np.median(e)), "points": tr.count, "still": [[int(frames[a]), int(frames[b])] for a, b in calm]}
    return {"path": best, "shot": s, "tracks": tr, "facts": facts}
