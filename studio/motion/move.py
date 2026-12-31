"""One moving thing of a project: found, measured, saved and read again.

    moves/<id>/move.json     name, how it was measured and how exact that is
    moves/<id>/path.npz      frames (source numbers) and matrix: object to scene. The object stands on z = 0 of its own space
    moves/<id>/shape.npz     what was seen of it, with texture coordinates, and a closed body for physics
    moves/<id>/stills/*.jpg  the pictures on it
    masks/<layer>/           its outline, an ordinary mask layer

These folders are the only record. project.json belongs to the window that has the project open, and Blender can add a moving thing meanwhile.
"""

from __future__ import annotations

import re
import shutil
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from studio.compositing.matte import MaskFiles
from studio.core.errors import StudioError
from studio.core.transforms import apply_similarity
from studio.jobs.context import JobContext
from studio.motion import follow as following
from studio.motion import locate as locating
from studio.motion import outline, shape
from studio.scene import fuse
from studio.storage.files import read_json, write_json
from studio.storage.project import MaskLayer, Project
from studio.tracking.solver import UNSOLVED, Solve

VERSION = 1


def moves(p: Project, solve_id: str | None = None) -> list[dict]:
    """All moving things, oldest first. With a solve only those that belong to it."""
    out = []
    for f in p.path("moves").glob("*/move.json"):
        d = read_json(f)
        if isinstance(d, dict) and d.get("version") == VERSION and re.fullmatch(r"[0-9a-f]{10}", str(d.get("id"))) and (solve_id is None or d.get("solve") == solve_id):
            out.append(d)
    return sorted(out, key=lambda d: d["created"])


def remove(p: Project, move_id: str) -> None:
    if re.fullmatch(r"[0-9a-f]{10}", move_id):
        shutil.rmtree(p.path("moves", move_id), ignore_errors=True)


def adopt_layers(p: Project) -> bool:
    """Take over the mask layers of moving things that were added from Blender."""
    have, new = {d["id"] for d in p.data["layers"]}, False
    for d in moves(p):
        if d["layer"]["id"] not in have and MaskFiles(p, d["layer"]["id"]).frames() and not d.get("layer_removed"):
            p.put_layer(MaskLayer.from_dict(d["layer"]))
            new = True
    from studio.jobs.remote import adopt_cut_outs
    return adopt_cut_outs(p) or new


def load(p: Project, d: dict, alignment: np.ndarray) -> dict:
    """Path and shape, moved along when the scene was turned or scaled since."""
    folder = p.path("moves", d["id"])
    with np.load(folder / "path.npz") as z:
        out = {k: z[k] for k in z.files}
    with np.load(folder / "shape.npz") as z:
        out |= {k: z[k] for k in z.files}
    m = np.asarray(alignment) @ np.linalg.inv(np.array(d["alignment"]))
    if np.abs(m - np.eye(4)).max() > 1e-6:
        s = float(np.cbrt(np.linalg.det(m[:3, :3])))
        q = out["matrix"].copy()
        q[:, :3, :3] = m[:3, :3] / s @ q[:, :3, :3]
        q[:, :3, 3] = apply_similarity(m, q[:, :3, 3])
        out["matrix"] = q
        for k in ("vertices", "body_vertices"):
            out[k] = (out[k] * s).astype(np.float32)
    return out


def track(p: Project, info: dict, pts, solve: Solve, alignment: np.ndarray, layer: MaskLayer, name: str, stands: str, ctx: JobContext, depth_model: str) -> dict:
    """Measure the movement and the shape of what a mask layer covers."""
    if solve.meta["kind"] not in ("free", "zoom"):
        raise StudioError("no_movement", "Movement in space can only be measured when the camera itself moved.", "This shot was solved as a tripod shot, which has no real distances.")
    files = MaskFiles(p, layer.id)
    lo, hi = max(p.frame_range[0], int(solve.frames[0])), min(p.frame_range[1], int(solve.frames[-1]))
    frames = np.array([f for f in files.frames() if lo <= f <= hi and solve.status[solve.index(f)] != UNSOLVED])
    frames = np.array([f for f in frames if (m := files.read(int(f))) is not None and following.box_of(m) is not None])
    if len(frames) < 10:
        raise StudioError("too_short", "The object is visible on too few frames.", "Propagate its mask through the clip first.")
    memory: dict[int, np.ndarray] = {}

    def mask_of(f: int) -> np.ndarray | None:
        if f not in memory:
            if len(memory) > 40:
                memory.clear()
            m = files.read(f)
            if m is None:
                return None
            n, lab, st, _ = cv2.connectedComponentsWithStats((m > 127).astype(np.uint8), connectivity=8)
            if n > 2:  # specks elsewhere are not the object
                keep = st[:, cv2.CC_STAT_AREA] > 0.12 * st[1:, cv2.CC_STAT_AREA].max()
                keep[0] = False
                m = keep[lab].astype(np.uint8) * 255
            memory[f] = m
        return memory[f]

    frames = _stretch(frames, files.keys(), mask_of)
    if len(frames) < 10:
        raise StudioError("too_short", "The object is visible on too few frames.", "Draw the box on a frame where it is clearly visible.")
    first, last = int(frames[0]), int(frames[-1])
    with ctx.stage("Following the object"):
        tr, pics = following.follow(info, pts, mask_of, first, last, ctx)
        tr = tr.keep(np.isin(tr.frame, frames)) if tr.count else tr
    model = None
    rel = (p.data.get("model") or {}).get("active")
    if rel and (p.path(rel) / "objects.json").exists():
        from studio.scene.build import load as load_model
        model = load_model(p.path(rel), alignment)
        if model[1]["solve"] != solve.meta["id"]:
            model = None
    ground = locating.ground_of(solve, alignment, model, bool(p.data["scene"].get("floor", False)))
    folder = p.path("moves", uuid.uuid4().hex[:10])
    tmp = folder.with_name(f".{folder.name}.partial")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "stills").mkdir(parents=True)
    try:
        found = None
        if tr.count >= 12:
            with ctx.stage("Estimating distances"):
                pick = np.unique(np.linspace(0, len(frames) - 1, int(np.clip(len(frames) // 8, 6, 32))).astype(int))
                deep = locating.Depths(info, pts, solve, alignment, frames[pick], depth_model, mask_of, ctx)
            with ctx.stage("Solving its movement"):
                try:
                    found = locating.locate(info, solve, alignment, tr, pics, frames, deep, mask_of, ground, ctx, stands)
                except StudioError as e:
                    if stands == "free" or ground is None:
                        raise
                    ctx.log(e.message)
        if found is not None and (found["facts"]["points"] < 12 or found["facts"]["error_px"] > 2.5):
            found = None
        if found is None:
            if stands == "free":
                raise StudioError("few_features", "Too few points could be followed on this object.", "Choose an object that is larger in the picture or has more visible detail.")
            with ctx.stage("Solving its movement"):
                found = outline.locate(info, solve, alignment, frames, mask_of, ground, ctx)
            ctx.warn("rough_move", "This object is too small or too smooth to follow single points on it.", "Its path was measured from its outline on the ground, which is less exact.")
            matrix, data = found["matrix"], _plain_box(found["size"])
        else:
            with ctx.stage("Measuring its shape"):
                matrix, data = _shaped(info, pts, solve, found, frames, mask_of, ground, tmp / "stills", depth_model, ctx)
        np.savez(tmp / "path.npz", frames=frames, matrix=matrix)
        np.savez(tmp / "shape.npz", **data)
        body = data["body_vertices"]
        d = {"version": VERSION, "id": folder.name, "name": name, "created": time.time(), "solve": solve.meta["id"], "alignment": np.asarray(alignment).tolist(),
             "layer": asdict(layer), "first": first, "last": last, "facts": found["facts"], "size": np.ptp(body, axis=0).tolist(), "body": str(data["body_kind"]),
             "stands": stands, "stills": sorted(int(f.stem) for f in (tmp / "stills").glob("*.jpg")),
             "path_length": float(np.linalg.norm(np.diff(matrix[:, :3, 3], axis=0), axis=1).sum())}
        write_json(tmp / "move.json", d)
        for old in moves(p):  # measured again: the new result takes the place of the old one
            if old["layer"]["id"] == layer.id:
                remove(p, old["id"])
        tmp.replace(folder)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return d


def _stretch(frames: np.ndarray, keys: list[int], mask_of) -> np.ndarray:
    """The frames around the approved mask in which this is surely one and the same object: no gap, no jump, no sudden change of size."""
    seen = []
    for f in frames:
        m = mask_of(int(f))
        b = following.box_of(m)
        on = m[b[1]:b[3], b[0]:b[2]] > 127
        y, x = np.nonzero(on)
        seen.append((x.mean() + b[0], y.mean() + b[1], np.sqrt(on.sum())))
    seen = np.array(seen)
    gap = np.diff(frames)
    side = np.minimum(seen[1:, 2], seen[:-1, 2])
    # Compared with how it moved just before, because fast things and fast cameras move far from one frame to the next.
    v = np.diff(seen[:, :2], axis=0) / gap[:, None]
    odd = np.zeros(len(v))
    for i in range(1, len(v)):
        odd[i] = np.linalg.norm(v[i] - np.median(v[max(0, i - 5):i], axis=0)) / side[i]
    grow = np.abs(np.log(seen[1:, 2] / seen[:-1, 2]))
    cut = np.flatnonzero((gap > 12) | (odd > 0.9) | (grow > np.log(1.6))) + 1
    parts = np.split(np.arange(len(frames)), cut)
    want = [q for q in parts if any(frames[q[0]] <= k <= frames[q[-1]] for k in keys)]
    return frames[max(want or parts, key=len)]


def _plain_box(size: np.ndarray) -> dict:
    x, y, z = size
    v = np.array([[(-1) ** (i + 1) * x / 2, (-1) ** (i // 2 + 1) * y / 2, z * (i // 4)] for i in range(8)], np.float32)
    f = np.array([[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]], np.int32)
    return {"vertices": v, "faces": f, "still": np.full(12, -1, np.int16), "uv": np.zeros((12, 3, 2), np.uint16), "rgb": np.full((8, 3), 150, np.uint8), "views": np.zeros(0, int),
            "body_vertices": v, "body_faces": f, "body_kind": "box"}


def _grid(v: np.ndarray, f: np.ndarray, n: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Every triangle in four, n times, so that a picture fits on it."""
    v = v.astype(np.float32)
    for _ in range(n):
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        u, at = np.unique(e, axis=0, return_inverse=True)
        a, b, c = at.reshape(3, -1) + len(v)
        v = np.concatenate([v, v[u].mean(1)])
        f = np.concatenate([np.stack(x, 1) for x in ((f[:, 0], a, c), (a, f[:, 1], b), (c, b, f[:, 2]), (a, b, c))])
    return v, f.astype(np.int32)


def _shaped(info, pts, solve, found: dict, frames, mask_of, ground, stills: Path, depth_model: str, ctx: JobContext) -> tuple[np.ndarray, dict]:
    from scipy.spatial import cKDTree

    from studio.scene.build import _texture
    path, shot, tr = found["path"], found["shot"], found["tracks"]
    boxes = {}
    for f in frames:
        m = mask_of(int(f))
        b = following.box_of(m)
        boxes[int(f)] = b, bool(b[0] < 3 or b[1] < 3 or b[2] > m.shape[1] - 3 or b[3] > m.shape[0] - 3)
    ids = shape.choose(shot, path, frames, boxes)
    views, guides, on = shape.views_of(info, pts, solve, shot, path, tr, frames, mask_of, ids, stills, depth_model, ctx)
    made = shape.shell(views, guides, on, path.x, ctx)
    up = np.median(np.einsum("nji,j->ni", path.r, np.array([0, 0, 1.0])), axis=0)
    up /= np.linalg.norm(up)
    pts3 = path.x if made is None else made[0]
    bottom = float(np.percentile(pts3 @ up, 1))
    if found["facts"]["mode"] == "ground" and ground is not None:
        bottom = min(bottom + 0.1 * float(np.ptp(pts3 @ up)), float(np.median(ground(path.t[:, :2]) - path.t[:, 2])))
    b = shape.body(pts3, up, bottom)
    if made is None or b["kind"] == "box":  # the clean box is a better picture of it than the rough surface
        vert, faces = _grid(b["vertices"], b["faces"])
    else:
        vert, faces, voxel = made
        # The side that was never filmed is closed with the hull.
        hv, hf = _grid(b["vertices"], b["faces"], 3)
        far = cKDTree(vert).query(hv[hf].mean(1))[0] > 4 * voxel
        faces = np.concatenate([faces, hf[far] + len(vert)])
        vert = np.concatenate([vert, hv]).astype(np.float32)
        used, faces = np.unique(faces, return_inverse=True)
        vert, faces = vert[used], faces.reshape(-1, 3).astype(np.int32)
    n, _ = fuse.normals(vert, faces)
    still, uv, rgb = _texture(vert, faces, n, views)
    # From the object's own space to one that stands on the ground, in the middle of its body.
    ax = b["axes"].copy()
    if np.linalg.det(ax) < 0:
        ax[:, 0] *= -1
    c = (b["vertices"].min(0) + b["vertices"].max(0)) / 2
    q = b["vertices"] @ ax
    c = ax @ np.r_[(q.min(0) + q.max(0))[:2] / 2, q[:, 2].min()]
    m = np.tile(np.eye(4), (len(frames), 1, 1))
    m[:, :3, :3] = path.r @ ax
    m[:, :3, 3] = path.r @ c + path.t
    return m, {"vertices": ((vert - c) @ ax).astype(np.float32), "faces": faces, "still": still, "uv": uv, "rgb": rgb, "views": np.array([v.frame for v in views]),
               "body_vertices": ((b["vertices"] - c) @ ax).astype(np.float32), "body_faces": b["faces"].astype(np.int32), "body_kind": b["kind"]}


def inside(vert: np.ndarray, things: list[dict], voxel: float) -> np.ndarray:
    """Which places of the scene are really a part of something that moves, filmed while it stood there."""
    out = np.zeros(len(vert), bool)
    for a in things:
        lo, hi = a["body_vertices"].min(0), a["body_vertices"].max(0)
        pad = 0.05 * float((hi - lo).max()) + 1.5 * voxel
        for m in a["matrix"][:: max(1, len(a["matrix"]) // 60)]:
            j = np.flatnonzero(np.linalg.norm(vert - m[:3, 3], axis=1) < np.linalg.norm(hi - lo) + pad)
            q = (vert[j] - m[:3, 3]) @ m[:3, :3]
            out[j[((q > lo - pad) & (q < hi + pad)).all(1) & (q[:, 2] > lo[2] + 1.8 * voxel)]] = True
    return out
