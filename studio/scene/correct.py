"""The user knows better: an area of one frame gets another name, or is looked at again more closely.

The area is outlined in that frame, found again from other places of the camera, and the surface that most of them agree on becomes an
object of its own. So a correction made on one frame holds for the whole scene.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import cv2
import numpy as np

from studio.core.errors import StudioError
from studio.jobs.context import JobContext
from studio.scene import fuse, objects
from studio.storage.files import read_json, write_json
from studio.tracking.solver import Solve


class Views:
    """The surface of a model as single frames see it."""

    def __init__(self, info: dict, solve: Solve, alignment: np.ndarray, vert: np.ndarray, voxel: float, rgb_of):
        from studio.scene.stereo import scene_cameras
        self.info, self.solve, self.v, self.voxel, self.rgb_of = info, solve, vert, voxel, rgb_of
        self.r, self.t, _, _ = scene_cameras(solve, alignment)
        self._seen: dict[int, tuple] = {}

    def seen(self, f: int) -> tuple[np.ndarray, np.ndarray]:
        """Vertices without anything in front of them, and where they are in the picture, 0..1."""
        if f not in self._seen:
            i = self.solve.index(f)
            k = self.solve.intrinsics(i)
            c = self.v @ self.r[i].T + self.t[i]
            uv = k.project_camera(c) / [k.width, k.height]
            j = np.flatnonzero((c[:, 2] > 0) & np.isfinite(uv).all(1) & (np.nan_to_num(uv, nan=-1) >= 0).all(1) & (np.nan_to_num(uv, nan=2) < 1).all(1))
            w, h = 960, 540
            q, z = (uv[j] * [w, h]).astype(int), c[j, 2].astype(np.float32)
            near = np.full((h, w), 1e30, np.float32)
            np.minimum.at(near, (q[:, 1], q[:, 0]), z)
            # Points must not show through the gaps between the points of a nearer surface.
            n = 2 * int(np.clip(np.ceil(0.8 * self.voxel * k.fx / k.width * w / float(np.percentile(z, 20) if len(z) else 1)), 1, 6)) + 1
            near = cv2.erode(near, np.ones((n, n), np.uint8))
            on = z < near[q[:, 1], q[:, 0]] * 1.012 + 2.5 * self.voxel
            self._seen[f] = j[on], uv[j[on]]
        return self._seen[f]

    def under(self, f: int, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vertices a view sees, and which of them a mask covers."""
        j, uv = self.seen(f)
        h, w = mask.shape
        return j, mask[(uv[:, 1] * h).astype(int), (uv[:, 0] * w).astype(int)] > 127


def _inner(m: np.ndarray) -> np.ndarray:
    k = max(3, m.shape[1] // 500) | 1
    return cv2.erode(m, np.ones((k, k), np.uint8))


def everywhere(view: Views, frame: int, mask: np.ndarray, frames: list[int], sam, ctx: JobContext, most: int = 8) -> np.ndarray:
    """All vertices of the thing that a mask shows on one frame."""
    j, on = view.under(frame, _inner(mask))
    seed = j[on]
    if len(seed) < 12:
        raise StudioError("no_surface_there", "The scene has no surface there.", "Choose an area nearer to the camera, or build the scene with more detail.")
    # What lies far behind the rest shows past the edge of the object.
    i = view.solve.index(frame)
    z = view.v[seed] @ view.r[i, 2] + view.t[i, 2]
    mid, spread = np.median(z), np.percentile(z, 75) - np.percentile(z, 25)
    seed = seed[np.abs(z - mid) < 4 * spread + 6 * view.voxel]
    hit, seen = np.zeros(len(view.v), np.float32), np.zeros(len(view.v), np.float32)
    first = np.zeros(len(view.v), bool)
    first[seed] = True
    seen[j] += 1.5
    hit[j[first[j]]] += 1.5
    if hasattr(sam, "grab"):
        part = {f: np.flatnonzero(first[view.seen(f)[0]]) for f in frames if f != frame}
        good = sorted((f for f in part if len(part[f]) > 0.35 * len(seed)), key=lambda f: -len(part[f]))
        good = [good[k] for k in np.unique(np.linspace(0, len(good) - 1, most).astype(int))] if good else []
        for n, f in enumerate(good):
            ctx.check()
            ctx.progress((n + 1) / len(good), f"Other view {n + 1} of {len(good)}")
            uv = view.seen(f)[1][part[f]]
            c = np.median(uv, axis=0)
            c = uv[np.argmin(np.abs(uv - c).sum(1))]
            lo, hi = np.percentile(uv, 2, axis=0), np.percentile(uv, 98, axis=0)
            rgb = view.rgb_of(f)
            m = sam.predict(rgb, [[*c, 1]], [*lo, *hi])
            k, inside = view.under(f, _inner(m))
            both = (inside & first[k]).sum()
            if both < 0.6 * len(part[f]) or inside.sum() > 6 * len(part[f]):  # it found something else
                continue
            seen[k] += 1
            hit[k[inside]] += 1
    out = (hit > 0.5 * seen) & (hit > 0)
    # Only what hangs together with the marked area.
    p = np.flatnonzero(out)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    pairs = cKDTree(view.v[p]).query_pairs(2.6 * view.voxel, output_type="ndarray")
    n, lab = connected_components(coo_matrix((np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])), (len(p), len(p))), directed=False)
    share = np.bincount(lab, first[p], n) / max(1, first[p].sum())
    return p[(share > 0.04)[lab]]


def look_closer(rgb: np.ndarray, box: list, sam, name: objects.Labeller) -> list[tuple[np.ndarray, str, float]]:
    """What is inside a box, looked at enlarged: masks for the whole picture, kinds, and how sure they are."""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = np.array(box) * [w, h, w, h]
    side = max(x1 - x0, y1 - y0, h / 6)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a0, b0 = int(np.clip(cx - side, 0, w)), int(np.clip(cy - side * 0.6, 0, h))
    a1, b1 = int(np.clip(cx + side, 0, w)), int(np.clip(cy + side * 0.6, 0, h))
    cut = rgb[b0:b1, a0:a1]
    share = name.shares(cut)
    share[objects.TO_GROUP[objects.SKY]] *= 0.3
    small = [cv2.resize(share[k], (cut.shape[1], cut.shape[0]), interpolation=cv2.INTER_LINEAR) for k in range(len(share))]
    lab = np.stack(small).argmax(0)
    want = np.zeros(cut.shape[:2], bool)
    want[int(max(0, y0 - b0)):int(y1 - b0), int(max(0, x0 - a0)):int(x1 - a0)] = True
    free, out = want.copy(), []
    regions = []
    if hasattr(sam, "everything"):
        for m in sam.everything(cut, (14, 10), least=0.004, most=0.6, alike=0.7):
            on = cv2.resize(m["mask"], (cut.shape[1], cut.shape[0]), interpolation=cv2.INTER_LINEAR) > 0
            if (on & want).sum() > 0.7 * on.sum() and on.sum() > 0.02 * want.sum():
                regions.append((m["score"], on))
        regions.sort(key=lambda q: -q[0] * np.sqrt(q[1].sum()))
    for _, on in regions:
        part = on & free
        if part.sum() < 0.6 * on.sum():
            continue
        mean = np.array([s[part].mean() for s in small])
        k = int(mean.argmax())
        out.append((part, objects.GROUPS[k], float(mean[k])))
        free &= ~on
    for k in np.unique(lab[free]) if free.sum() > 0.15 * want.sum() else []:
        part = free & (lab == k)
        part = cv2.morphologyEx(part.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
        if part.sum() > 0.08 * want.sum():
            out.append((part, objects.GROUPS[k], float(small[k][part].mean())))
    # Neighbouring regions of one kind of ground are one thing.
    full = []
    for kind in dict.fromkeys(o[1] for o in out):
        same = [o for o in out if o[1] == kind]
        for g in ([same] if kind in objects.SPREAD else [[o] for o in same]):
            m = np.zeros((h, w), np.uint8)
            m[b0:b1, a0:a1] = np.any([o[0] for o in g], axis=0) * 255
            full.append((m, kind, float(np.mean([o[2] for o in g]))))
    return full


def same_ground(a: dict, meta: dict, verts: np.ndarray, kind: str) -> bool:
    """Whether a closer look only gives another word for the ground or the wall that is there already."""
    on = np.zeros(len(a["vertices"]), bool)
    on[verts] = True
    own = a["owner"][on[a["faces"]].all(1)]
    if not len(own):
        return False
    most = np.bincount(own).argmax()
    now = next((e["kind"] for e in meta["objects"] if e["index"] == most), "")
    return any(kind in s and now in s for s in (objects.SPREAD, {"wall", "building"})) or (kind == now and np.mean(own == most) > 0.9 and np.mean(a["owner"][own[0] == a["owner"]] == most) > 0.9 and len(own) > 0.8 * (a["owner"] == most).sum())


def _describe(e: dict, p: np.ndarray, area: float, voxel: float, eyes: np.ndarray) -> None:
    lo, hi = np.percentile(p, 1, axis=0), np.percentile(p, 99, axis=0)
    cell = max(voxel * 1.6, float(np.ptp(p[:, :2], axis=0).max()) / 400)
    e.update(center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), bottom=float(lo[2]), area=area, points=len(p),
             distance=float(np.linalg.norm(eyes - (lo + hi) / 2, axis=1).min()), outline=[c.round(3).tolist() for c in objects.footprint(p[:, :2], cell)])


def assign(folder: Path, parts: list[tuple[np.ndarray, str, float]], eyes: np.ndarray, to_model: np.ndarray) -> list[str]:
    """Give sets of vertices to new objects of these kinds. Returns their names. eyes are camera places, to_model brings them to the model's own space."""
    from studio.core.transforms import apply_similarity
    from studio.scene.build import color_of
    meta = read_json(folder / "objects.json")
    with np.load(folder / "model.npz") as z:
        a = {k: z[k] for k in z.files}
    v, f = a["vertices"], a["faces"]
    eyes = apply_similarity(to_model, eyes)
    area = fuse.normals(v, f)[1]
    touched, names = set(), []
    for verts, kind, sure in parts:
        on = np.zeros(len(v), bool)
        on[verts] = True
        face = on[f].sum(1) >= 2
        if face.sum() < 8:
            continue
        touched |= set(np.unique(a["owner"][face]).tolist())
        same = [e for e in meta["objects"] if e["kind"] == kind and not e.get("guessed")]
        if kind in objects.SPREAD and same:  # ground is one object, however many pieces it has
            a["owner"][face] = same[0]["index"]
            touched.add(same[0]["index"])
            names.append(same[0]["name"])
            continue
        i = max((e["index"] for e in meta["objects"]), default=-1) + 1
        a["owner"][face] = i
        n = 1
        used = {e["name"] for e in meta["objects"]}
        title = kind.capitalize()
        while (name := f"{title} {n}" if n > 1 or same else title) in used:
            n += 1
        meta["objects"].append({"id": uuid.uuid4().hex[:8], "index": i, "name": name, "kind": kind, "color": color_of(kind), "sure": round(sure, 3), "hidden": False, "by_hand": True})
        touched.add(i)
        names.append(name)
    keep = []
    for e in meta["objects"]:
        if e["index"] in touched and not e.get("guessed"):
            face = a["owner"] == e["index"]
            if face.sum() < 8:
                continue
            _describe(e, v[np.unique(f[face])], float(area[face].sum()), meta["voxel"], eyes)
        keep.append(e)
    left = np.isin(a["owner"], [e["index"] for e in keep])
    if not left.all():
        big = max(keep, key=lambda e: e["area"])
        a["owner"][~left] = big["index"]
    meta["objects"] = keep
    tmp = folder / "model.tmp.npz"
    np.savez(tmp, **a)
    tmp.replace(folder / "model.npz")
    write_json(folder / "objects.json", meta)
    return names


def nearest_objects(xyz: np.ndarray, a: dict, meta: dict) -> np.ndarray:
    """For places in the scene, such as the solved points, the index of the object they lie on, or -1."""
    from scipy.spatial import cKDTree
    of = np.full(len(a["vertices"]), -1, np.int32)
    of[a["faces"].ravel()] = np.repeat(a["owner"], 3)
    guessed = [e["index"] for e in meta["objects"] if e.get("guessed")]
    j = np.flatnonzero((of >= 0) & ~np.isin(of, guessed))
    if not len(j) or not len(xyz):
        return np.full(len(xyz), -1, np.int32)
    d, i = cKDTree(a["vertices"][j]).query(xyz, workers=-1)
    return np.where(d < 6 * meta["voxel"], of[j[i]], -1).astype(np.int32)


def name_points(info: dict, solve: Solve, rgb_of, ctx: JobContext, name: objects.Labeller, looks: int = 8) -> np.ndarray:
    """What the solved points lie on, before there is a model of the scene: a group number per point, or -1."""
    if not name.g.gpu:  # several seconds a picture on a processor
        looks = min(looks, 3)
    votes = np.zeros((len(solve.xyz), len(objects.GROUPS)), np.float32)
    w, h = info["width"], info["height"]
    for n, i in enumerate(np.unique(np.linspace(0, len(solve.frames) - 1, looks + 2)[1:-1].astype(int))):
        ctx.check()
        ctx.progress((n + 1) / looks, f"View {n + 1} of {looks}")
        uv, z = solve.project(int(i))
        q = np.nan_to_num(uv, nan=-1)
        on = np.flatnonzero((z > 0) & (q >= 0).all(1) & (q[:, 0] < w) & (q[:, 1] < h))
        if not len(on):
            continue
        s = name.shares(rgb_of(int(solve.frames[i])), 2)
        s[objects.TO_GROUP[objects.SKY]] = 0
        x, y = (q[on, 0] * objects.LW / w).astype(int), (q[on, 1] * objects.LH / h).astype(int)
        votes[on] += s[:, y, x].T
    outdoors = sum(votes[:, objects.GROUPS.index(g)].sum() for g in ("building", "road", "tree", "grass")) > sum(votes[:, objects.GROUPS.index(g)].sum() for g in ("floor", "ceiling", "rug"))
    for a, b in (objects.OUTDOORS if outdoors else objects.INDOORS).items():
        votes[:, objects.GROUPS.index(b)] += votes[:, objects.GROUPS.index(a)]
        votes[:, objects.GROUPS.index(a)] = 0
    # A point among many of another kind is more likely one of them.
    from scipy.spatial import cKDTree
    p = votes / np.maximum(votes.sum(1, keepdims=True), 1e-9)
    if len(p) > 12:
        near = cKDTree(solve.xyz).query(solve.xyz, 9)[1]
        p = 0.4 * p + 0.6 * p[near].mean(1)
    return np.where(votes.sum(1) > 0, p.argmax(1), -1).astype(np.int16)
