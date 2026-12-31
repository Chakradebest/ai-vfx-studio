"""Jobs that Blender asks for. Each leaves an export behind that the add-on can read, and says where it is."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from studio import edition
from studio.compositing.matte import MaskFiles, mask_size
from studio.core.errors import StudioError
from studio.jobs import services
from studio.jobs.context import JobContext
from studio.storage.files import read_json, write_json
from studio.storage.project import MaskLayer, Project


def exported(p: Project) -> Path:
    return Path(p.data["export"].get("target") or p.path("exports", "blender"))


def _run(p: Project, job: str, q: dict, ctx: JobContext) -> dict:
    r = services.JOBS[job](p, q, ctx)
    services.apply_result(p, r)
    return r


def track_video(p: Project | None, q: dict, ctx: JobContext) -> dict:
    """From a video file to scenes for Blender: import, match the camera of every shot, export."""
    from studio.jobs import shots
    src = Path(q["video"])
    if not src.exists():
        raise StudioError("no_file", "The video was not found.", str(src))
    folder = src.parent if os.access(src.parent, os.W_OK) else Path.home() / "Documents"
    name, n = src.stem, 2
    while (folder / f"{name}.vfxproj").exists():
        old = Project.open(folder / f"{name}.vfxproj") if (folder / f"{name}.vfxproj/project.json").exists() else None
        if old and old.media and Path(old.media["path"]) == src and old.data["active_solve"] and not q.get("fresh"):  # tracked before
            return {"scenes": _export_all(old, ctx), "project": str(old.root)}
        name, n = f"{src.stem} {n}", n + 1
    p = Project.create(folder, name)
    _run(p, "import_media", {"path": str(src), "sequence_fps": float(q.get("fps") or 24)}, ctx)
    if q.get("focal_mm"):
        p.data["camera"].update(mode="approx", focal_mm=float(q["focal_mm"]))
    _run(p, "auto", {"depth": bool(q.get("map"))}, ctx)  # only the 3D place needs it
    if len(shots.cuts_of(p)) > 1:
        r = shots.track_shots(p, {"depth": bool(q.get("map"))}, ctx)
        services.apply_result(p, r)
    if q.get("map"):
        for d in shots.all_of(p):
            s = p if d == p.root else Project.open(d)
            sv = s.data["active_solve"] and read_json(s.solve_dir(s.data["active_solve"]) / "solve.json")
            if sv and sv["kind"] in ("free", "zoom"):
                _run(s, "build_scene", {"preset": edition.QUALITY}, ctx)
    p.save()
    return {"scenes": _export_all(p, ctx), "project": str(p.root)}


def _export_all(p: Project, ctx: JobContext) -> list[dict]:
    from studio.jobs import shots
    out = []
    for d in shots.all_of(p):
        s = p if d == p.root else Project.open(d)
        if s.data["active_solve"]:
            r = services.export(s, {"target": str(exported(s))}, ctx)["export"]
            out.append({"name": s.name, "path": str(Path(r["path"]) / "scene.json")})
    return out


def map_scene(p: Project, q: dict, ctx: JobContext) -> dict:
    _run(p, "build_scene", {"preset": q.get("preset", edition.QUALITY)}, ctx)
    services.export(p, {"target": q["target"]}, ctx)
    return {"count": len(read_json(p.path(p.data["model"]["active"], "objects.json"))["objects"])}


def _flat(s, f: int, points: np.ndarray) -> np.ndarray:
    """From the footage without lens distortion, as Blender shows it, to the footage as it was filmed. 0..1."""
    k = s.intrinsics(s.index(f))
    size = np.array([k.width, k.height], float)
    return np.clip(k.normalized_to_pixel(k.distort_normalized(k.pinhole().pixel_to_normalized(np.asarray(points, float) * size))) / size, 0, 1)


def whole(eng, rgb: np.ndarray, x: float, y: float) -> np.ndarray:
    """What is at a place. A click on somebody's shirt means the person, not the shirt."""
    from studio.ai.models import is_installed
    from studio.scene import objects
    m = eng.predict(rgb, [[x, y, 1]], None)
    if not is_installed("upernet-convnext-tiny"):
        return m
    share = services._labeller().shares(rgb, 2)
    h, w = share.shape[1:]
    at = share[:, min(h - 1, int(y * h)), min(w - 1, int(x * w))]
    k = max((objects.GROUPS.index(g) for g in objects.MOBILE), key=lambda i: at[i])
    if at[k] < 0.3:
        return m
    n, lab, st, _ = cv2.connectedComponentsWithStats((share[k] > 0.3).astype(np.uint8), connectivity=8)
    one = lab[min(h - 1, int(y * h)), min(w - 1, int(x * w))]
    if one == 0:
        return m
    region = lab == one
    x0, y0, bw, bh = (int(v) for v in st[one, :4])
    pad = 0.04
    box = [max(0, x0 / w - pad * bw / w), max(0, y0 / h - pad * bh / h), min(1, (x0 + bw) / w + pad * bw / w), min(1, (y0 + bh) / h + pad * bh / h)]
    ys, xs = np.nonzero(cv2.erode(region.astype(np.uint8), np.ones((3, 3), np.uint8)))
    more = []
    if len(xs) > 20:  # its upper and lower part too
        for q in (0.12, 0.85):
            row = np.quantile(ys, q)
            i = np.flatnonzero(np.abs(ys - row) < 2)
            more.append([float((np.median(xs[i]) + 0.5) / w), float((row + 0.5) / h), 1])
    tries = [m, eng.predict(rgb, [[x, y, 1]], box), eng.predict(rgb, [[x, y, 1], *more], box)] + ([eng.grab(rgb, box)] if hasattr(eng, "grab") else [])

    def fits(a: np.ndarray) -> float:
        b = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA) > 127
        return float((b & region).sum() / max(1, (b | region).sum()))
    return max(tries, key=fits)


def cut_out(p: Project, q: dict, ctx: JobContext) -> dict:
    """Outline what was clicked and carry it through the clip. With "layer" the click adds to an outline, or takes away from it.

    {"frame", "points": [[x, y, 1 or 0]], "layer", "name", "target"}. Like moving things it leaves project.json alone.
    """
    from studio.export.exporter import export_moves
    from studio.segmentation.propagate import propagate
    info, pts = services.load_media(p)
    s, _ = services._scene(p)
    f = int(q["frame"])
    pt = np.array(q["points"], float).reshape(-1, 3)
    pt[:, :2] = _flat(s, f, pt[:, :2])
    eng, rgb = services.engine_for(p.data.get("mask_engine", "auto")), services._frame_rgb(p, f)
    with ctx.stage("Selecting object"):
        if q.get("layer"):
            layer = p.layer(q["layer"])
            base = MaskFiles(p, layer.id).read(f)
            base = np.zeros(rgb.shape[:2], np.uint8) if base is None else base
            m = base.copy()
            for x, y, on in pt:
                part = eng.predict(rgb, [[x, y, 1]], None)
                if on:
                    m = np.maximum(m, part)
                else:  # what is taken away must not be the whole of it
                    part = part if (part & base).astype(bool).sum() < 0.6 * (base > 127).sum() else cv2.circle(np.zeros_like(m), (int(x * m.shape[1]), int(y * m.shape[0])), m.shape[1] // 60, 255, -1)
                    m[part > 127] = 0
        else:
            m = whole(eng, rgb, *pt[0, :2]) if len(pt) == 1 else eng.predict(rgb, pt.tolist(), None)
            layer = p.new_layer("Cut-out")
        if not (m > 127).any():
            raise StudioError("nothing_selected", "Nothing was selected there.", "Click nearer to the middle of it.")
        files = MaskFiles(p, layer.id)
        files.write(f, cv2.resize(m, mask_size(info)) if m.shape[::-1] != mask_size(info) else m, key=True)
    if not q.get("layer"):
        name = q.get("name") or services._called(p, layer.id, f)
        used, base_name, n = {x.name for x in p.layers()}, "Cut-out" if name == "Moving thing" else name, 2
        name = base_name
        while name in used:
            name, n = f"{base_name} {n}", n + 1
        layer.name = name
        from studio.scene.objects import MOBILE
        layer.exclude_from_tracking = base_name.lower() in MOBILE or bool(q.get("moves"))
        p.put_layer(layer)
    a, b = p.frame_range
    propagate(p, layer.id, info, pts, a, b, p.data.get("mask_engine", "auto"), None, ctx)
    layer = p.layer(layer.id)
    write_json(p.mask_dir(layer.id) / "layer.json", layer.__dict__)
    with ctx.stage("Sending it to Blender"):
        export_moves(p, Path(q["target"]), ctx, {layer.id})
    return {"layer": {"id": layer.id, "name": layer.name}}


def set_place(p: Project, q: dict, ctx: JobContext) -> dict:
    """Say where the floor is, or how large something is. {"floor": three or more places} or {"a", "b", "distance"} or {"turn": degrees}.

    Nothing moves in the picture. "matrix" in the answer brings places from before to where they are now.
    """
    from studio.core.transforms import apply_similarity
    from studio.reconstruction.alignment import rotate_z, set_distance, set_ground
    s, a = services._scene(p)
    if q.get("floor"):
        eye = apply_similarity(a, s.centers[len(s.centers) // 2][None])[0]
        new = set_ground(a, np.array(q["floor"], float), eye)
        p.data["scene"].update(floor=True)
    elif q.get("distance"):
        new = set_distance(a, q["a"], q["b"], float(q["distance"]))
        p.data["scene"].update(metric=True, scale_note="Scale set from a known distance.")
    else:
        new = rotate_z(a, float(q["turn"]))
    p.data["alignment"] = new.tolist()
    services.keep_alignment(p)
    p.save()
    services.export(p, {"target": q["target"]}, ctx)
    return {"matrix": (new @ np.linalg.inv(a)).tolist()}


def adopt_cut_outs(p: Project) -> bool:
    """Take over mask layers that were made from Blender."""
    have, new = {d["id"] for d in p.data["layers"]}, False
    gone = set(p.data.get("dropped_layers") or [])
    for f in p.path("masks").glob("*/layer.json"):
        d = read_json(f)
        if isinstance(d, dict) and d.get("id") == f.parent.name and d["id"] not in have | gone:
            p.put_layer(MaskLayer.from_dict(d))
            new = True
    return new


JOBS = {f.__name__: f for f in (track_video, map_scene, cut_out, set_place)}
