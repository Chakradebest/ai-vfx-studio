"""From a solved shot to a model of the whole scene: textured surface, separate named objects, and a map.

    model.npz       vertices, faces, per face its object and the still that shows it best, texture coordinates, vertex colors
    objects.json    what every object is, where it stands and how large it is
    stills/*.jpg    pictures without lens distortion that texture the model
"""

from __future__ import annotations

import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from studio.ai.models import is_installed
from studio.core.errors import StudioError
from studio.core.transforms import apply_similarity
from studio.depth.align import fit_frame
from studio.depth.estimator import model_size, open_model, prepare
from studio.jobs.context import JobContext
from studio.media.stream import FrameStream, fit_size
from studio.scene import fuse, objects, stereo
from studio.scene.stereo import H, View, W
from studio.storage.files import read_json, write_json
from studio.tracking.solver import Solve

DETAIL = {"preview": (32, 4.5), "balanced": (64, 3.0), "high": (96, 2.0)}  # views, voxel size in pixels at the middle distance
STILL = 1920
# Every kind has its own color, so that dots and maps can be read at a glance: ground is orange, buildings are blue, trees green, cars red.
COLORS = {"road": "#FF8A1F", "floor": "#FF8A1F", "ground": "#E8A33D", "pavement": "#FFB454", "rug": "#D98C5F", "grass": "#B5CC3A", "hill": "#8FA83C",
          "building": "#2F7DFF", "wall": "#4C94FF", "ceiling": "#9DB8E8", "stairs": "#7C8CFF", "fence": "#B98A5A", "glass": "#9BD8FF",
          "tree": "#2FBF4A", "bush": "#1F9E6B", "pot": "#C96F3B", "car": "#FF3B3B", "truck": "#D4145A", "person": "#FFE14A", "bicycle": "#FF7AB8", "boat": "#F25C9A",
          "animal": "#D9B500", "water": "#19C8D6", "chair": "#B05CFF", "sofa": "#8A4FE0", "table": "#D65CFF", "cabinet": "#A9743D", "bed": "#C48CFF", "box": "#C98B2B",
          "lamp": "#FFF07A", "pole": "#C9CED6", "sign": "#FF5CD0", "screen": "#33E0C0", "bench": "#9C5B2E", "painting": "#E05CA8", "cushion": "#F0A0D0", "scene": "#B8BEC8"}


def color_of(kind: str) -> str:
    if kind in COLORS:
        return COLORS[kind]
    import colorsys
    import hashlib
    h = int(hashlib.sha1(kind.encode()).hexdigest()[:6], 16)
    return "#%02X%02X%02X" % tuple(round(255 * c) for c in colorsys.hls_to_rgb((h % 997) / 997, 0.5 + 0.16 * (h // 997 % 3) / 2, 0.75))


def build(info: dict, pts, solve: Solve, alignment: np.ndarray, folder: Path, preset: str = "balanced", ctx: JobContext | None = None,
          depth_model: str = "depth-anything-v2-small", most_views: int | None = None, movers: list | None = None, flight: dict | None = None) -> dict:
    """movers are functions from a frame to the mask of something that moves, which is no part of the scene."""
    ctx = ctx or JobContext()
    if solve.meta["kind"] not in ("free", "zoom"):
        raise StudioError("no_movement", "A scene can only be built when the camera moved through it.", "This shot was solved as a tripod shot, which has no real distances.")
    if not is_installed(depth_model):
        raise StudioError("model_missing", "The depth model is missing.", "Download it in System.", {"model": depth_model})
    most, size = DETAIL[preset]
    most = most_views or most
    r, t, eyes, unit = stereo.scene_cameras(solve, alignment)
    good_points = solve.conf >= 0.2
    xyz = apply_similarity(alignment, solve.xyz[good_points])
    ids = stereo.choose(solve, r, t, eyes, xyz, most)
    if len(ids) < 5:
        raise StudioError("few_views", "There are too few solved frames to build a scene.", "Use a longer range with more camera movement.")
    w, h = info["width"], info["height"]
    sw, sh = fit_size(w, h, STILL)
    tmp = folder.with_name(f".{folder.name}.partial")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "stills").mkdir(parents=True)
    try:
        # --- views -----------------------------------------------------------
        distorted = solve.k.has_distortion
        maps = solve.k.undistort_map(sw, sh) if distorted else None

        def load(i: int) -> View:
            f = int(solve.frames[i])
            rgb = next(iter(FrameStream(info, pts, f, f, 1, (sw, sh), "rgb24", queue_size=1)))[1]
            if maps:
                rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 91])[1].tofile(tmp / "stills" / f"{f:06d}.jpg")
            k = solve.intrinsics(i)
            m = np.array([[k.fx * W / w, 0, k.cx * W / w], [0, k.fy * H / h, k.cy * H / h], [0, 0, 1.0]])
            return View(f, m, r[i], t[i], cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA))

        views: list[View] = []
        with ctx.stage("Choosing views"), ThreadPoolExecutor(4) as ex:
            for v in ex.map(load, ids):
                ctx.check()
                views.append(v)
                ctx.progress(len(views) / len(ids), f"View {len(views)} of {len(ids)}")
            stereo.partners(views, xyz)
        with ctx.stage("Measuring distances"):
            mw, mh = model_size(w, h, 518)
            net = open_model(depth_model, mw, mh, 1)
            guides = []
            for v in views:
                ctx.check()
                d = net(pixel_values=prepare(cv2.resize(v.rgb, (mw, mh), interpolation=cv2.INTER_AREA)[None]))["predicted_depth"][0]
                uv, z = v.project(xyz.astype(np.float32))
                on = (z > 0) & (uv > 0).all(1) & (uv[:, 0] < W) & (uv[:, 1] < H)
                fit = fit_frame(d, uv[on], z[on].astype(float), W, H)
                far = float(np.percentile(z[on], 99)) * 5 if on.sum() > 20 else float(np.linalg.norm(np.ptp(xyz, axis=0))) * 3
                if fit is None:
                    ctx.log(f"View {v.frame}: the depth estimate does not fit the solved points")
                    guides.append(np.full((H, W), far / 5, np.float32))
                    continue
                inv = cv2.resize(d.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) * fit[0] + fit[1]
                guides.append((1 / np.maximum(inv, 1 / far)).astype(np.float32))
            del net
            stereo.measure_all(views, guides, xyz, ctx)
        # --- names -----------------------------------------------------------
        shares, skies, parts = [], [None] * len(views), []
        if is_installed("upernet-convnext-tiny"):
            with ctx.stage("Recognizing objects"):
                name = objects.Labeller(1 if preset == "preview" else 3, 2 if preset == "high" else 1)

                def look(v: View):
                    ctx.check()
                    full = cv2.imdecode(np.fromfile(tmp / "stills" / f"{v.frame:06d}.jpg", np.uint8), cv2.IMREAD_COLOR)
                    return name(cv2.cvtColor(full, cv2.COLOR_BGR2RGB))

                with ThreadPoolExecutor(4) as ex:
                    for i, (a, sky, p) in enumerate(ex.map(look, views)):
                        shares.append(a), parts.append(p)
                        skies[i] = cv2.resize(sky.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                        ctx.progress((i + 1) / len(views), f"View {i + 1} of {len(views)}")
                del name
            with ctx.stage("Leaving out what moves"):
                moving = objects.find_passing(views, shares)
                ctx.log(f"{moving} moving things were left out")
        else:
            ctx.warn("no_names", "Objects were not recognized, because the model for it is not installed.", "Download it in System and build the scene again.")
        for v in views:  # what the user or the tracking knows to move
            for mask_of in movers or []:
                m = mask_of(v.frame)
                if m is None or not (m > 127).any():
                    continue
                m = cv2.remap(m, *solve.k.undistort_map(m.shape[1], m.shape[0]), cv2.INTER_LINEAR) if distorted else m
                m = cv2.dilate(cv2.resize(m, (W, H), interpolation=cv2.INTER_AREA), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 100
                v.passing = m if v.passing is None else v.passing | m
        # --- surface ---------------------------------------------------------
        with ctx.stage("Building the surface"):
            middle = float(np.median(np.concatenate([v.depth[v.measured][::50] for v in views if v.measured.any()] or [np.ones(1)])))
            far = 2.2 * middle
            voxel = middle / views[0].k[0, 0] * size
            good = [fuse.usable(v, far, s) for v, s in zip(views, skies)]
            for g, v in zip(good, views):
                if v.passing is not None:
                    g &= ~v.passing
            keys, sdf, weight = fuse.distance_field(views, good, voxel, ctx)
            ctx.check()
            vert, faces = fuse.surface(keys, sdf, weight, voxel)
            del keys, sdf, weight
            vert, faces = fuse.tidy(vert, faces, voxel)
        if len(faces) < 100:
            raise StudioError("no_surface", "No surface could be built from this shot.", "Film with more sideways movement, or try the High quality solve.")
        with ctx.stage("Separating objects"):
            n, area = fuse.normals(vert, faces)
            around = np.bincount(faces.ravel(), np.repeat(area / 3, 3), len(vert))
            if shares:
                votes = objects.vote(vert, views, shares)
                things = objects.separate(vert, fuse.edges_of(faces), votes, around, voxel, views, parts)
            else:
                things = [objects.Thing("scene", np.arange(len(vert)), 1.0)]
        with ctx.stage("Adding the picture"):
            still, uv, rgb = _texture(vert, faces, n, views)
            entries, owner = _describe(vert, faces, things, around, voxel, eyes)
            extra = _close_ground(vert, things, rgb, voxel)
            if extra is not None:
                v2, f2, c2 = extra
                i = len(things)
                lo, hi = np.percentile(v2, 1, axis=0), np.percentile(v2, 99, axis=0)
                entries.append({"id": uuid.uuid4().hex[:8], "index": i, "name": "Filled ground", "kind": "ground", "color": color_of("ground"), "sure": 0.0, "guessed": True,
                                "center": ((lo + hi) / 2).tolist(), "size": (hi - lo).tolist(), "bottom": float(lo[2]),
                                "area": float(fuse.normals(v2, f2)[1].sum()), "distance": 0.0, "points": len(v2), "hidden": False, "outline": []})
                faces, vert = np.concatenate([faces, f2 + len(vert)]), np.concatenate([vert, v2])
                owner = np.concatenate([owner, np.full(len(f2), i, np.int32)])
                still = np.concatenate([still, np.full(len(f2), -1, np.int16)])
                uv, rgb = np.concatenate([uv, np.zeros((len(f2), 3, 2), np.uint16)]), np.concatenate([rgb, c2])
        np.savez(tmp / "model.npz", vertices=vert, faces=faces, owner=owner, still=still, uv=uv, rgb=rgb)
        meta = {"preset": preset, "voxel": voxel, "views": [v.frame for v in views], "measured": float(np.mean([v.measured.mean() for v in views])),
                "vertices": len(vert), "faces": len(faces), "solve": solve.meta["id"], "alignment": np.asarray(alignment).tolist(),
                "bounds": [np.percentile(vert, 0.5, axis=0).tolist(), np.percentile(vert, 99.5, axis=0).tolist()], "objects": entries}
        with ctx.stage("Finding the light"):
            write_json(tmp / "light.json", _light({"vertices": vert, "faces": faces, "owner": owner, "rgb": rgb}, meta, views, solve, alignment, info, pts, flight, tmp, ctx))
        write_json(tmp / "objects.json", meta)
        shutil.rmtree(folder, ignore_errors=True)
        folder.parent.mkdir(parents=True, exist_ok=True)
        tmp.replace(folder)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {k: v for k, v in meta.items() if k not in ("objects", "alignment", "views")} | {"count": len(entries)}


def _light(a: dict, meta: dict, views: list[View], solve: Solve, alignment, info: dict, pts, flight: dict | None, folder: Path, ctx: JobContext) -> dict:
    """Direction and strength of the light, and a picture of the surroundings for reflections (surroundings.exr)."""
    from studio.media.images import write_exr
    from studio.scene import light
    some = views[:: max(1, len(views) // 12)]
    cams = [(v.r, v.t, lambda c, v=v: np.stack([c[:, 0], c[:, 1]], 1) / np.where(np.abs(c[:, 2:]) < 1e-9, 1e-9, c[:, 2:]) * [v.k[0, 0], v.k[1, 1]] + [v.k[0, 2], v.k[1, 2]], H) for v in some]
    known = None
    if flight is not None and "sun" in flight:
        from studio.calibration.autodetect import to_scene
        turn = to_scene(stereo.scene_cameras(solve, alignment)[2], pts[solve.frames] - pts[0], flight)
        known = flight["sun"] @ turn.T if turn is not None else None
    out = light.estimate(a, meta, ctx, light.cut_off(a["vertices"], meta["voxel"], cams), known)
    sky = light.surroundings([(cv2.resize(v.rgb, (W // 2, H // 2), interpolation=cv2.INTER_AREA), np.diag([0.5, 0.5, 1]) @ v.k, v.r) for v in some])
    write_exr(folder / "surroundings.exr", dict(zip("RGB", np.moveaxis(sky, -1, 0))), half=True)
    return out


def _usual_color(p: np.ndarray, views: list[View]) -> np.ndarray:
    """The color each place has in the middle of all views that show it."""
    for v in views:
        v.soft = cv2.GaussianBlur(v.rgb, (0, 0), 2.0)
    out = np.zeros((len(p), 3), np.float32)
    step = 200_000
    for a in range(0, len(p), step):
        q = p[a:a + step]
        c = np.full((len(q), len(views), 3), np.nan, np.float32)
        for i, v in enumerate(views):
            j, x, y, _ = objects.see(v, q, 0.02)
            c[j, i] = v.soft[y.astype(int), x.astype(int)]
        c = np.sort(c, axis=1)  # not a number comes last
        n = np.isfinite(c[..., 0]).sum(1)
        out[a:a + step] = np.nan_to_num(c[np.arange(len(q)), np.maximum(n - 1, 0) // 2])
    return out


def _texture(vert: np.ndarray, faces: np.ndarray, n: np.ndarray, views: list[View]):
    """For every triangle the view that shows it largest and most squarely, its place in that picture, and a color per vertex."""
    mid = vert[faces].mean(1)
    best = np.zeros(len(faces), np.float32)
    still = np.full(len(faces), -1, np.int16)
    color, amount = np.zeros((len(vert), 3), np.float32), np.zeros(len(vert), np.float32)
    usual = _usual_color(mid, views)
    for i, v in enumerate(views):
        j, x, y, z = objects.see(v, mid, 0.02)
        to = v.eye.astype(np.float32) - mid[j]
        to /= np.linalg.norm(to, axis=1, keepdims=True)
        edge = np.minimum(np.minimum(x, W - x) / W, np.minimum(y, H - y) / H)
        s = np.maximum(np.einsum("ij,ij->i", n[j], to), 0.02) / z**2 * np.minimum(1, edge / 0.04)
        # A picture in which this place looks unlike it usually does shows something passing by, or a reflection.
        odd = np.abs(v.soft[y.astype(int), x.astype(int)].astype(np.float32) - usual[j]).max(1)
        s *= np.where(odd > 45, 0.05, 1.0)
        m = s > best[j]
        best[j[m]], still[j[m]] = s[m], i
        j, x, y, z = objects.see(v, vert, 0.02)
        color[j] += v.rgb[y.astype(int), x.astype(int)] / z[:, None]
        amount[j] += 1 / z
    # Neighbours in the same picture have no seam between them, so a triangle follows the majority around it.
    from scipy.sparse import coo_matrix
    f = np.arange(len(faces))
    touch = coo_matrix((np.ones(3 * len(faces), np.float32), (faces.ravel(), np.repeat(f, 3))), (len(vert), len(faces))).tocsr()
    for _ in range(3):
        at = coo_matrix((np.ones(len(f), np.float32), (f, still.astype(np.int64) + 1)), (len(faces), len(views) + 1)).tocsr()
        most = np.asarray((touch.T @ (touch @ at)).argmax(1)).ravel() - 1
        change = np.flatnonzero((most != still) & (most >= 0))
        for i in np.unique(most[change]):  # only where the other picture really shows it
            c = change[most[change] == i]
            still[c[objects.see(views[i], mid[c], 0.02)[0]]] = i
    uv = np.zeros((len(faces), 3, 2), np.uint16)
    for i, v in enumerate(views):
        j = np.flatnonzero(still == i)
        if len(j):
            q, _ = v.project(vert[faces[j]])
            uv[j] = np.clip(np.stack([q[..., 0] / W, 1 - q[..., 1] / H], -1), 0, 1) * 65535
    rgb = color / np.maximum(amount, 1e-9)[:, None]
    none = amount == 0
    rgb[none] = np.median(rgb[~none], axis=0) if (~none).any() else 128
    return still, uv, np.clip(rgb, 0, 255).astype(np.uint8)


def _close_ground(vert, things, rgb, voxel):
    """A sheet of ground under everything, so that places the camera never saw are not holes. Height and color come from the ground around them."""
    flat = [t.verts for t in things if t.kind in objects.SPREAD - {"ceiling"}]
    if not flat:
        return None
    low = np.concatenate(flat)
    if len(low) < 300:
        return None
    lo = np.percentile(vert[:, :2], 0.3, axis=0)
    hi = np.percentile(vert[:, :2], 99.7, axis=0)
    cell = max(3 * voxel, float((hi - lo).max()) / 420)
    n = np.ceil((hi - lo) / cell).astype(int) + 1

    def grid(idx):
        q = ((vert[idx, :2] - lo) / cell).astype(int)
        ok = (q >= 0).all(1) & (q < n).all(1)
        return idx[ok], q[ok, 1] * n[0] + q[ok, 0]

    size = int(n[0] * n[1])
    j, c = grid(low)
    count = np.bincount(c, minlength=size).astype(np.float32).reshape(n[1], n[0])
    known = (count > 0).astype(np.float32)
    layer = np.stack([np.bincount(c, x, size).reshape(n[1], n[0]) for x in (vert[j, 2], *(rgb[j, k].astype(float) for k in range(3)))], -1).astype(np.float32) / np.maximum(count, 1)[..., None]
    total, weight = np.zeros_like(layer), np.zeros_like(known)
    for s, k in ((1.2, 1.0), (4, 0.03), (14, 1e-3), (50, 3e-5)):
        total += k * cv2.GaussianBlur(layer * known[..., None], (0, 0), s)
        weight += k * cv2.GaussianBlur(known, (0, 0), s)
    layer = total / np.maximum(weight, 1e-12)[..., None]
    _, c = grid(np.arange(len(vert)))
    seen = (np.bincount(c, minlength=size).reshape(n[1], n[0]) > 0).astype(np.uint8)
    r = 2 * int(np.clip(max(n) // 22, 2, 25)) + 1
    pad = cv2.copyMakeBorder(seen, r, r, r, r, cv2.BORDER_CONSTANT)
    inside = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)))[r:-r, r:-r]
    cs, _ = cv2.findContours(inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    inside = cv2.drawContours(np.zeros_like(inside), [c for c in cs if cv2.contourArea(c) > 0.02 * size], -1, 1, -1)
    solid = cv2.erode((count >= 0.9 * (cell / voxel) ** 2).astype(np.uint8), np.ones((3, 3), np.uint8))  # where the real ground was seen, nothing is added
    y, x = np.nonzero((inside[:-1, :-1] & inside[1:, :-1] & inside[:-1, 1:] & inside[1:, 1:]) & ~(solid[:-1, :-1] & solid[1:, 1:]))
    if not len(x):
        return None
    num = np.arange(size).reshape(n[1], n[0])
    a, b, c, d = num[y, x], num[y, x + 1], num[y + 1, x + 1], num[y + 1, x]
    f = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    used, f = np.unique(f, return_inverse=True)
    gy, gx = np.divmod(used, n[0])
    v = np.stack([lo[0] + (gx + 0.5) * cell, lo[1] + (gy + 0.5) * cell, layer[gy, gx, 0] - 0.35 * voxel], 1).astype(np.float32)
    return v, f.reshape(-1, 3).astype(np.int32), np.clip(layer[gy, gx, 1:], 0, 255).astype(np.uint8)


def _describe(vert, faces, things, around, voxel, eyes):
    """Facts about every object, and the object of every triangle."""
    of = np.full(len(vert), -1, np.int32)
    names: dict[str, int] = {}
    entries = []
    low = float(np.percentile(vert[:, 2], 5))
    kinds = [t.kind for t in things]
    for i, t in enumerate(things):
        of[t.verts] = i
        p = vert[t.verts]
        lo, hi = np.percentile(p, 1, axis=0), np.percentile(p, 99, axis=0)
        names[t.kind] = names.get(t.kind, 0) + 1
        title = t.kind.capitalize() + (f" {names[t.kind]}" if kinds.count(t.kind) > 1 else "")
        cell = max(voxel * 1.6, float(np.ptp(p[:, :2], axis=0).max()) / 400)
        entries.append({"id": uuid.uuid4().hex[:8], "index": i, "name": title, "kind": t.kind, "color": color_of(t.kind), "sure": round(t.sure, 3),
                        "center": ((lo + hi) / 2).tolist(), "size": (hi - lo).tolist(), "bottom": float(lo[2]) if len(p) else low, "area": float(around[t.verts].sum()),
                        "distance": float(np.linalg.norm(eyes - (lo + hi) / 2, axis=1).min()), "points": len(p), "hidden": False,
                        "outline": [c.round(3).tolist() for c in objects.footprint(p[:, :2], cell)]})
    return entries, of[faces].max(1).astype(np.int32)


# --- using a finished model --------------------------------------------------
def load(folder: Path, alignment: np.ndarray | None = None) -> tuple[dict, dict]:
    """(arrays, description). When the scene was moved or scaled since, the model follows."""
    meta = read_json(folder / "objects.json")
    if meta is None:
        raise StudioError("no_model", "There is no scene model yet.", "Press Build scene first.")
    with np.load(folder / "model.npz") as z:
        a = {k: z[k] for k in z.files}
    for e in meta["objects"]:  # models from before 0.3 had other colors
        e["color"] = color_of(e["kind"])
    if alignment is not None:
        m = np.asarray(alignment) @ np.linalg.inv(np.array(meta["alignment"]))
        if np.abs(m - np.eye(4)).max() > 1e-6:
            s = float(np.cbrt(np.linalg.det(m[:3, :3])))
            a["vertices"] = apply_similarity(m, a["vertices"]).astype(np.float32)
            meta["voxel"] *= s
            for e in meta["objects"]:
                p = a["vertices"][np.unique(a["faces"][a["owner"] == e["index"]])]
                if len(p):
                    lo, hi = np.percentile(p, 1, axis=0), np.percentile(p, 99, axis=0)
                    e.update(center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), bottom=float(lo[2]), area=e["area"] * s * s, distance=e["distance"] * s)
                e["outline"] = [(apply_similarity(m, np.c_[np.array(c), np.zeros(len(c))])[:, :2]).tolist() for c in e["outline"]]
    return a, meta


def merge(folder: Path, ids: list[str]) -> None:
    """Join objects that belong together. The largest one keeps its name."""
    meta = read_json(folder / "objects.json")
    with np.load(folder / "model.npz") as z:
        a = {k: z[k] for k in z.files}
    es = sorted((e for e in meta["objects"] if e["id"] in ids), key=lambda e: -e["area"])
    if len(es) < 2:
        return
    keep = es[0]
    a["owner"][np.isin(a["owner"], [e["index"] for e in es])] = keep["index"]
    p = a["vertices"][np.unique(a["faces"][a["owner"] == keep["index"]])]
    lo, hi = np.percentile(p, 1, axis=0), np.percentile(p, 99, axis=0)
    cell = max(meta["voxel"] * 1.6, float(np.ptp(p[:, :2], axis=0).max()) / 400)
    keep.update(center=((lo + hi) / 2).tolist(), size=(hi - lo).tolist(), bottom=float(lo[2]), area=sum(e["area"] for e in es), points=len(p),
                distance=min(e["distance"] for e in es), outline=[c.round(3).tolist() for c in objects.footprint(p[:, :2], cell)])
    meta["objects"] = [e for e in meta["objects"] if e["id"] not in {x["id"] for x in es[1:]}]
    tmp = folder / "model.tmp.npz"
    np.savez(tmp, **a)
    tmp.replace(folder / "model.npz")
    write_json(folder / "objects.json", meta)


def spots(folder: Path, solve: Solve, alignment: np.ndarray, info: dict, object_id: str, first: int, last: int) -> tuple[int, list, list]:
    """The frame that shows an object best, with a box around it and points on it, all in 0..1. For starting a mask."""
    a, meta = load(folder, alignment)
    e = next(x for x in meta["objects"] if x["id"] == object_id)
    p = a["vertices"][np.unique(a["faces"][a["owner"] == e["index"]])]
    rng = np.random.default_rng(0)
    p = p[rng.choice(len(p), min(3000, len(p)), replace=False)]
    other = a["vertices"][:: max(1, len(a["vertices"]) // 60000)]
    r, t, _, _ = stereo.scene_cameras(solve, alignment)
    w, h = info["width"], info["height"]
    best = None
    fs = [f for f in meta["views"] if first <= f <= last]
    for f in fs or np.unique(np.linspace(first, last, 24).astype(int)):
        i = solve.index(int(f))
        k = solve.intrinsics(i)

        def look(q, i=i, k=k):
            c = q @ r[i].T + t[i]
            uv = k.project_camera(c) / [w, h]
            ok = (c[:, 2] > 0) & np.isfinite(uv).all(1) & (np.nan_to_num(uv) > 0.005).all(1) & (np.nan_to_num(uv) < 0.995).all(1)
            return uv, c[:, 2], ok

        uv, z, ok = look(p)
        if ok.sum() < 20:
            continue
        # A coarse depth picture of the whole model says what is hidden.
        ouv, oz, ook = look(other)
        g = np.full((90, 160), 1e30, np.float32)
        q = (ouv[ook] * [160, 90]).astype(int)
        np.minimum.at(g, (q[:, 1], q[:, 0]), oz[ook].astype(np.float32))
        g = cv2.erode(g, np.ones((3, 3), np.uint8))  # nothing shows through between the points
        q = (np.nan_to_num(uv) * [160, 90]).astype(int).clip(0, [159, 89])
        seen = ok & (z < 1.03 * g[q[:, 1], q[:, 0]] + 2 * meta["voxel"])
        if seen.sum() < 20:
            continue
        box = np.r_[np.percentile(uv[seen], 1, axis=0), np.percentile(uv[seen], 99, axis=0)]
        size = float(np.prod(box[2:] - box[:2]))
        score = np.sqrt(size) * seen.mean() ** 2
        if best is None or score > best[0]:
            c = uv[seen]
            mid = np.median(c, axis=0)
            pts = [mid] + [c[np.argmin(np.abs(c - (mid + d * (box[2:] - box[:2]) * 0.25)).sum(1))] for d in (np.array([1, 0]), np.array([-1, 0]), np.array([0, 1]), np.array([0, -1]))]
            best = score, int(f), box.tolist(), [[float(x), float(y), 1] for x, y in pts]
    if best is None:
        raise StudioError("not_visible", "This object is not clearly visible on any frame of the range.", "Choose another object, or click it yourself in Masking.")
    return best[1], best[2], best[3]


__all__ = ["DETAIL", "build", "color_of", "load", "merge", "spots"]
