"""Every long operation of the studio as a plain function: (project, params, ctx) -> result dict.

The desktop worker, the command line and the tests all call these. They write derived data into the project
folder but never project.json; :func:`apply_result` does that in the process that owns the project.
"""

from __future__ import annotations

import shutil
import uuid
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from studio import edition
from studio.compositing.matte import MaskFiles, exclusion, mask_size
from studio.core.errors import StudioError
from studio.jobs.context import JobContext
from studio.storage.files import read_json, write_json
from studio.storage.project import Project, _relative


def load_media(p: Project) -> tuple[dict, np.ndarray]:
    """Media info with a verified current path, and the presentation times of all frames."""
    info = dict(p.media, path=str(p.media_path()))
    f = p.path("media", "index.npz")
    if not f.exists():
        raise StudioError("index_missing", "The frame index of this project is missing.", "Import the footage again.")
    with np.load(f) as z:
        return info, z["pts"]


# ------------------------------------------------------------------ media
def import_media(p: Project, q: dict, ctx: JobContext) -> dict:
    from studio.calibration.autodetect import detect
    from studio.media.probe import apply_index, build_index, probe
    from studio.media.scrub import FrameServer
    src = Path(q["path"])
    with ctx.stage("Reading metadata"):
        info = probe(src, float(q.get("sequence_fps") or 24))
    with ctx.stage("Indexing frames"):
        index = build_index(info, ctx.progress, lambda: ctx.cancelled)
        info = apply_index(info, index)
    flight = None
    with ctx.stage("Recognizing the camera"):
        try:
            info["detected"], flight = detect(info, index["pts"])
        except StudioError as e:  # the footage can be used without it
            ctx.log(f"Camera recognition: {e.message}")
            info["detected"] = {}
    copied = None
    if q.get("copy") and info["kind"] == "video":
        with ctx.stage("Copying footage"):
            dst = p.path("media", "source" + src.suffix.lower())
            _copy(src, dst, ctx)
            copied = str(dst.relative_to(p.root))
    p.path("media").mkdir(exist_ok=True)
    np.savez(p.path("media", "index.npz"), **index)
    p.path("media", "flight.npz").unlink(missing_ok=True)
    if flight:
        np.savez(p.path("media", "flight.npz"), **flight)
    info["relative"], info["copied"], info["proxy"] = _relative(Path(info["path"]), p.root), copied, None
    with ctx.stage("Making thumbnail"):
        srv = FrameServer(info, index["pts"], 480, 32)
        try:
            img = srv.get(info["frame_count"] // 2)
        finally:
            srv.close()
        cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(p.path("media", "thumb.jpg"))
    if edition.LIGHT and info["kind"] == "video" and max(info["width"], info["height"]) > 1920:
        from studio.media.proxy import make_proxy as run
        with ctx.stage("Making a small copy for smooth playback"):
            r = run(info, index["pts"], p.path("media", "proxy.mp4"), 960, ctx.progress, lambda: ctx.cancelled)
            info["proxy"] = {**r, "path": "media/proxy.mp4"}
    if info["vfr"]:
        ctx.warn("vfr", "This footage has a variable frame rate.",
                 "Every frame keeps its real time. The export writes a constant-rate copy for Blender.")
    if info.get("missing_numbers"):
        ctx.warn("sequence_gaps", f"{info['missing_numbers']} image numbers are missing in the sequence.",
                 "The images are used in order without the gaps.")
    return {"media": info}


def _copy(src: Path, dst: Path, ctx: JobContext) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp, size, done = dst.with_suffix(".part"), src.stat().st_size, 0
    if shutil.disk_usage(dst.parent).free < size * 1.05:
        raise StudioError("disk_full", "There is not enough disk space to copy the footage.", "Import it without copying.")
    try:
        with open(src, "rb") as a, open(tmp, "wb") as b:
            while block := a.read(1 << 23):
                ctx.check()
                b.write(block)
                done += len(block)
                ctx.progress(done / size, f"{done / 1e9:.1f} of {size / 1e9:.1f} GB")
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)


def make_proxy(p: Project, q: dict, ctx: JobContext) -> dict:
    from studio.media.proxy import make_proxy as run
    info, pts = load_media(p)
    with ctx.stage("Making proxy"):
        r = run(info, pts, p.path("media", "proxy.mp4"), int(q.get("long_side", 1280)), ctx.progress, lambda: ctx.cancelled)
    return {"proxy": {**r, "path": "media/proxy.mp4"}}


# ------------------------------------------------------------------ tracking
def track_folder(p: Project, tracking: dict) -> tuple[Path, dict]:
    from studio.tracking.pipeline import ALGO, settings_from
    s = settings_from(tracking)
    key_settings = asdict(s)
    key_settings.pop("device")
    _, sig = exclusion(p, p.media)
    key = p.stage_key("track", {"algo": ALGO, "settings": key_settings, "exclusion": sig})
    return p.path("cache", "track", key), {"settings": s, "key": key}


def track(p: Project, q: dict, ctx: JobContext) -> dict:
    from studio.tracking.pipeline import run_tracking
    from studio.tracking.store import TrackStore
    info, pts = load_media(p)
    folder, k = track_folder(p, {**p.data["tracking"], **q.get("tracking", {})})
    # Newer versions of the same settings sit next to the first one: older solves and the open window still use it.
    versions = sorted((d for d in folder.parent.glob(f"{k['key']}*") if d.is_dir()), key=lambda d: d.stat().st_ctime)
    if q.get("fresh") and versions:
        folder = folder.with_name(f"{k['key']}_{uuid.uuid4().hex[:6]}")
    elif versions:
        folder = versions[-1]
    cached = TrackStore.exists(folder)
    if not cached:
        fn, _ = exclusion(p, info)
        a, b = p.frame_range
        run_tracking(info, pts, a, b, k["settings"], folder, ctx, fn)
    else:
        ctx.log("Using tracks from an earlier run with the same settings")
    return {"tracks": {"key": folder.name, "cached": cached, "meta": read_json(folder / "meta.json")}}


def solve(p: Project, q: dict, ctx: JobContext) -> dict:
    from studio.reconstruction.alignment import auto_align
    from studio.reconstruction.pointcloud import color_points
    from studio.tracking.solver import Solve, SolveSettings, camera_settings
    from studio.tracking.solver import solve as run
    from studio.tracking.store import TrackStore
    info, pts = load_media(p)
    tr = track(p, q, ctx)["tracks"]
    st = TrackStore(p.path("cache", "track", tr["key"]))
    cs = camera_settings(p.data["camera"], info["width"], info)
    s = SolveSettings(**{**cs, **q.get("solve", {})})
    if p.data["tracking"].get("preset") == "preview":
        s.refine_fast_gaps = False
    ed = p.data["track_edits"]
    user = []
    for i, e in enumerate(ed["added"]):
        f = p.path("cache", "points", f"{e['id']}.npz")
        if f.exists() and not e.get("disabled"):
            with np.load(f) as z:
                user.append((10_000_000 + i, z["frames"], z["xy"]))
    disabled = {int(t) for t in ed["disabled"]} if ed.get("key") == tr["key"] else set()
    sid = uuid.uuid4().hex[:10]
    a, b = p.frame_range
    meta = run(st, info, pts, a, b, s, p.solve_dir(sid), ctx, disabled, user, q.get("label", ""))
    with ctx.stage("Coloring points"):
        sv = Solve(p.solve_dir(sid))
        color_points(sv, info, pts)
        m, note = auto_align(sv.r, sv.centers, sv.xyz, sv.conf, meta["kind"])
        m, metric = _measure(p, sv, pts, m, note)
    _name_points(p, sv, ctx)
    meta["track_key"] = tr["key"]
    write_json(p.solve_dir(sid) / "solve.json", meta)
    entry = {k: meta[k] for k in ("id", "label", "created", "kind", "metrics", "focal_confidence", "focal_uncertainty",
                                  "seconds", "track_key", "settings")}
    entry.update(focal_px=meta["intrinsics"]["fx"], alignment=m.tolist(), scale_note=note["note"], metric=metric, floor=note["ground"])
    if not note["ground"] and meta["kind"] in ("free", "zoom"):
        ctx.warn("no_floor", "No floor was found in this shot, so the ground in Blender is only a guess.",
                 "In Scene, pick three points on the ground and press Set as ground. Or use Place on footage in Blender.")
    return {"tracks": tr, "solve": entry}


def _name_points(p: Project, sv, ctx: JobContext) -> None:
    """What every solved point lies on, for its color. The solve is just as good without it."""
    from studio.ai.models import is_installed
    from studio.ai.runtime import available
    from studio.scene.correct import name_points
    if sv.meta["kind"] not in ("free", "zoom") or not available() or not is_installed("upernet-convnext-tiny") or not len(sv.xyz):
        return
    with ctx.stage("Recognizing objects"):
        try:
            np.save(sv.folder / "kinds.npy", name_points(p.media, sv, lambda f: _frame_rgb(p, f), ctx, _labeller(), 5 if edition.LIGHT else 8))
        except (StudioError, OSError, RuntimeError) as e:
            ctx.warn("no_names", "The points could not be named, so they show the colors of the footage.", str(e))


def _measure(p: Project, sv, pts, m: np.ndarray, note: dict) -> tuple[np.ndarray, bool]:
    """Real size from the flight record of a drone, when there is one that fits the solved path."""
    from studio.calibration.autodetect import real_scale
    f = p.path("media", "flight.npz")
    if not f.exists() or sv.meta["kind"] not in ("free", "zoom"):
        return m, False
    with np.load(f) as z:
        r = real_scale(sv.centers @ m[:3, :3].T + m[:3, 3], pts[sv.frames] - pts[0], {"time": z["time"], "track": z["track"]})
    if r is None:
        return m, False
    note["note"] = f"Real size, measured from the drone's flight record. About ±{max(1, round(100 * r['uncertainty']))}%."
    return np.diag([r["scale"]] * 3 + [1.0]) @ m, True


def track_point(p: Project, q: dict, ctx: JobContext) -> dict:
    from studio.tracking.pipeline import settings_from, track_from
    info, pts = load_media(p)
    a, b = p.frame_range
    fr, xy = track_from(info, pts, int(q["frame"]), (float(q["x"]), float(q["y"])), a, b, settings_from(p.data["tracking"]), ctx)
    if len(fr) < 5:
        raise StudioError("point_lost", "This point could not be followed.", "Choose a sharp corner or a high-contrast spot.")
    pid = uuid.uuid4().hex[:10]
    f = p.path("cache", "points", f"{pid}.npz")
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez(f, frames=fr, xy=xy)
    return {"point": {"id": pid, "frame": int(q["frame"]), "x": float(q["x"]), "y": float(q["y"]),
                      "first": int(fr[0]), "last": int(fr[-1])}}


# ------------------------------------------------------------------ masks
_engines: dict[str, object] = {}


def engine_for(name: str):
    from studio.segmentation.propagate import make_engine
    if name not in _engines:
        _engines[name] = make_engine(name)
    return _engines[name]


def _labeller():
    """The recognition model, kept for the next time. It shares the outline model, because freeing a second copy while the
    first one still holds results on the graphics card can crash the driver."""
    from studio.scene import objects
    if "names" not in _engines:
        sam = engine_for("auto")
        _engines["names"] = objects.Labeller(3, 1, sam if hasattr(sam, "everything") else None)
    return _engines["names"]


def _frame_rgb(p: Project, frame: int) -> np.ndarray:
    from studio.media.stream import FrameStream
    info, pts = load_media(p)
    return next(iter(FrameStream(info, pts, frame, frame, 1, mask_size(info), "rgb24")))[1]


def mask_predict(p: Project, q: dict, ctx: JobContext) -> dict:
    """Mask for clicks and an optional box. Written as a preview; the user approves it before it is used."""
    with ctx.stage("Selecting object"):
        eng = engine_for(q.get("engine", "auto"))
        rgb = _frame_rgb(p, int(q["frame"]))
        m = eng.grab(rgb, q["box"]) if q.get("box") and not q.get("points") and hasattr(eng, "grab") else eng.predict(rgb, q.get("points", []), q.get("box"))
    if not m.any():
        raise StudioError("nothing_selected", "Nothing was selected there.", "Click nearer to the middle of the object, or draw a box around it.")
    f = p.path("cache", "preview", f"{q['layer']}.png")
    f.parent.mkdir(parents=True, exist_ok=True)
    from studio.media.images import write_png
    write_png(f, m)
    return {"preview": {"layer": q["layer"], "frame": int(q["frame"]), "path": str(f), "engine": eng.id}}


def mask_suggest(p: Project, q: dict, ctx: JobContext) -> dict:
    from studio.media.images import write_png
    with ctx.stage("Looking for objects"):
        eng = engine_for(q.get("engine", "auto"))
        if not hasattr(eng, "suggest"):
            raise StudioError("needs_sam", "Suggestions need a SAM model.", "Download one in Diagnostics, or click the object yourself.")
        found = eng.suggest(_frame_rgb(p, int(q["frame"])))
    d = p.path("cache", "suggest")
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    out = []
    for i, s in enumerate(found):
        write_png(d / f"{i:03d}.png", s["mask"])
        out.append({"path": str(d / f"{i:03d}.png"), **{k: s[k] for k in ("score", "area", "box")}})
    return {"suggestions": {"frame": int(q["frame"]), "items": out, "engine": eng.id}}


def mask_propagate(p: Project, q: dict, ctx: JobContext) -> dict:
    from studio.segmentation.propagate import propagate
    info, pts = load_media(p)
    a, b = p.frame_range
    ids = q["layers"] if q.get("layers") else [q["layer"]]
    r = propagate(p, ids, info, pts, a, b, q.get("engine", "auto"), q.get("step"), ctx)
    return {"layers": [{"id": k, "engine": r["engine"], "keyframes": MaskFiles(p, k).keys()} for k in r["layers"]], "propagation": r}


# ------------------------------------------------------------------ depth
def depth(p: Project, q: dict, ctx: JobContext) -> dict:
    from studio.depth.estimator import run_depth
    info, pts = load_media(p)
    a, b = p.frame_range
    model, preset = q.get("model") or p.data["depth"]["model"], q.get("preset", edition.QUALITY)
    rel = f"cache/depth/{p.stage_key('depth', {'model': model, 'preset': preset})}"
    from studio.tracking.solver import Solve
    sv = Solve(p.solve_dir(p.data["active_solve"])) if p.data["active_solve"] else None
    r = run_depth(info, pts, a, b, p.path(rel), model, preset, ctx, solve=sv)
    if p.data["active_solve"]:
        r = align_depth(p, {"folder": rel}, ctx)["depth"]["meta"]
    return {"depth": {"active": rel, "model": model, "meta": r}}


def align_depth(p: Project, q: dict, ctx: JobContext) -> dict:
    from studio.depth.estimator import align_depth as run
    from studio.tracking.solver import Solve
    info, _ = load_media(p)
    rel = q.get("folder") or p.data["depth"]["active"]
    if not rel or not p.path(rel, "depth.json").exists():
        raise StudioError("no_depth", "There is no depth to align.", "Run depth estimation first.")
    if not p.data["active_solve"]:
        raise StudioError("no_solve", "Depth can only be aligned to a camera solve.", "Run Track and solve first.")
    r = run(p.path(rel), Solve(p.solve_dir(p.data["active_solve"])), info, ctx)
    return {"depth": {"active": rel, "model": r["model"], "meta": r}}


# ------------------------------------------------------------------ scene model
def _scene(p: Project):
    from studio.tracking.solver import Solve
    if not p.data["active_solve"]:
        raise StudioError("no_solve", "The camera has to be solved first.", "Run Track and solve.")
    return Solve(p.solve_dir(p.data["active_solve"])), np.array(p.data["alignment"]) if p.data["alignment"] else np.eye(4)


def build_scene(p: Project, q: dict, ctx: JobContext) -> dict:
    """Reconstruct everything the camera saw as separate, named, textured objects."""
    from studio.scene.build import build
    info, pts = load_media(p)
    s, a = _scene(p)
    rel = f"cache/model/{uuid.uuid4().hex[:10]}"
    from studio.motion.move import moves
    r = build(info, pts, s, a, p.path(rel), q.get("preset", edition.QUALITY), ctx, p.data["depth"]["model"], q.get("views"),
              movers=[MaskFiles(p, k).read for k in {*(d["layer"]["id"] for d in moves(p)), *(x.id for x in p.layers() if x.exclude_from_tracking and not x.invert)}], flight=_flight(p, info))
    if p.data["corrections"]:
        with ctx.stage("Applying your corrections"):
            for i, c in enumerate(p.data["corrections"]):
                ctx.progress((i + 1) / len(p.data["corrections"]), f"Correction {i + 1}")
                try:
                    _correct(p, info, pts, s, a, p.path(rel), c, JobContext(cancel=ctx.cancel_event))
                except StudioError as e:
                    ctx.log(f"Correction {i + 1}: {e.message}")
    old = (p.data.get("model") or {}).get("active")
    return {"model": {"active": rel, "replaces": old, "facts": r}}


def _correct(p: Project, info: dict, pts, s, a: np.ndarray, folder: Path, c: dict, ctx: JobContext) -> list[str]:
    from studio.media.stream import FrameStream
    from studio.scene import correct
    from studio.scene.build import load
    from studio.scene.stereo import scene_cameras
    arrays, meta = load(folder, a)
    frame, box = int(c["frame"]), [float(np.clip(v, 0, 1)) for v in c["box"]]
    pictures: dict[int, np.ndarray] = {}

    def rgb_of(f: int) -> np.ndarray:
        if f not in pictures:
            pictures[f] = next(iter(FrameStream(info, pts, f, f, 1, mask_size(info), "rgb24", queue_size=1)))[1]
        return pictures[f]

    view = correct.Views(info, s, a, arrays["vertices"], meta["voxel"], rgb_of)
    eng = engine_for(p.data.get("mask_engine", "auto"))
    if c.get("kind"):
        m = eng.grab(rgb_of(frame), box) if hasattr(eng, "grab") else eng.predict(rgb_of(frame), [], box)
        h, w = m.shape
        x0, y0, x1, y1 = (int(v) for v in np.array(box) * [w, h, w, h])
        area = np.zeros_like(m)
        area[y0:y1, x0:x1] = 255
        if (m > 127).sum() < 0.06 * (area > 0).sum():  # nothing stands out there, so all of it is meant
            m = area
        found = [(m, str(c["kind"])[:40], 1.0)]
    else:
        full = next(iter(FrameStream(info, pts, frame, frame, 1, (info["width"], info["height"]), "rgb24", queue_size=1)))[1]
        big = correct.look_closer(full, box, eng, _labeller())
        found = [(cv2.resize(m, mask_size(info), interpolation=cv2.INTER_AREA), k, q) for m, k, q in big]
    parts = []
    for m, k, q in found:
        try:
            verts = correct.everywhere(view, frame, m, meta["views"], eng, ctx)
            if c.get("kind") or not correct.same_ground(arrays, meta, verts, k):
                parts.append((verts, k, q))
        except StudioError:
            if c.get("kind"):
                raise
    if not parts:
        raise StudioError("nothing_found", "A closer look found nothing new there.", "If it is wrong, choose what it is in the menu instead.")
    parts.sort(key=lambda q: -len(q[0]))  # small things last, because they lie on large ones
    to_model = np.array(meta["alignment"]) @ np.linalg.inv(a)
    return correct.assign(folder, parts, scene_cameras(s, a)[2], to_model)


def correct_scene(p: Project, q: dict, ctx: JobContext) -> dict:
    """Give an area another name, or look at it again: {"frame", "box", "kind" or none}."""
    info, pts = load_media(p)
    s, a = _scene(p)
    rel = (p.data.get("model") or {}).get("active")
    if not rel or not p.path(rel, "objects.json").exists():
        raise StudioError("no_model", "There is no scene model yet.", "Press Build scene first.")
    c = {"frame": int(q["frame"]), "box": q["box"], "kind": q.get("kind") or None}
    with ctx.stage("Looking at the area"):
        names = _correct(p, info, pts, s, a, p.path(rel), c, ctx)
    return {"corrected": {"names": names, "correction": c}}


def _flight(p: Project, info: dict) -> dict | None:
    f = p.path("media", "flight.npz")
    if not f.exists():
        return None
    with np.load(f) as z:
        out = {k: z[k] for k in z.files}
    if "sun" not in out:  # imported before 0.3
        from studio.calibration.autodetect import _srt, parse_record, suns
        s = suns(info, parse_record(_srt(info)) or {})
        if s is not None:
            out["sun"] = s
            np.savez(f, **out)
    return out


def mask_object(p: Project, q: dict, ctx: JobContext) -> dict:
    """Start a mask layer from an object of the scene model."""
    from studio.media.images import write_png
    from studio.scene.build import spots
    info, _ = load_media(p)
    s, a = _scene(p)
    with ctx.stage("Finding the object"):
        lo, hi = max(p.frame_range[0], int(s.frames[0])), min(p.frame_range[1], int(s.frames[-1]))
        f, box, points = spots(p.path(p.data["model"]["active"]), s, a, info, q["object"], lo, hi)
        eng = engine_for(p.data.get("mask_engine", "auto"))
        m = eng.predict(_frame_rgb(p, f), points, box)
    if not m.any():
        raise StudioError("nothing_selected", "The object could not be outlined.", "Click it yourself in Masking.")
    d = p.path("cache", "preview", f"{q['layer']}.png")
    d.parent.mkdir(parents=True, exist_ok=True)
    write_png(d, m)
    return {"preview": {"layer": q["layer"], "frame": f, "path": str(d), "engine": eng.id}}


# ------------------------------------------------------------------ moving things
def _called(p: Project, layer_id: str, frame: int) -> str:
    """What the recognition model takes a masked thing for, or a neutral name when it is not sure."""
    from studio.ai.models import is_installed
    from studio.scene import objects
    m = MaskFiles(p, layer_id).read(frame)
    if m is None or not (m > 127).any() or not is_installed("upernet-convnext-tiny"):
        return "Moving thing"
    y, x = np.nonzero(m > 127)
    h, w = m.shape
    side = 2.2 * max(np.ptp(x) + 1, np.ptp(y) + 1, h / 8)
    cx, cy = (x.min() + x.max()) / 2, (y.min() + y.max()) / 2
    x0, x1, y0, y1 = (int(v) for v in (max(0, cx - side / 2), min(w, cx + side / 2), max(0, cy - side / 2), min(h, cy + side / 2)))
    share = _labeller().shares(_frame_rgb(p, frame)[y0:y1, x0:x1])
    on = cv2.resize(m[y0:y1, x0:x1], (share.shape[2], share.shape[1]), interpolation=cv2.INTER_AREA) > 127
    mean = share[:, on].mean(1)
    mean[[objects.GROUPS.index(g) for g in objects.SPREAD | {"sky", "wall", "building"}]] = 0
    k = int(mean.argmax())
    return objects.GROUPS[k].capitalize() if mean[k] > 0.35 else "Moving thing"


def track_move(p: Project, q: dict, ctx: JobContext) -> dict:
    """Find how a thing in the footage moves through the scene: a mask layer, or whatever is in a box or under clicks on one frame."""
    from studio.media.stream import FrameStream
    from studio.motion import close, move
    from studio.segmentation.propagate import propagate
    info, pts = load_media(p)
    s, a = _scene(p)
    if q.get("layer"):
        layer = p.layer(q["layer"])
    else:
        f = int(q["frame"])
        layer = p.new_layer("Moving thing")
        if q.get("flat"):  # drawn on the footage without lens distortion
            k = s.intrinsics(s.index(f))
            c = np.array(q["box"], float).reshape(2, 2) * [k.width, k.height]
            q = {**q, "box": np.clip(k.normalized_to_pixel(k.distort_normalized(k.pinhole().pixel_to_normalized(c))) / [k.width, k.height], 0, 1).ravel().tolist()}
        with ctx.stage("Selecting object"):
            eng, rgb = engine_for(q.get("engine", "auto")), _frame_rgb(p, f)
            m = eng.grab(rgb, q["box"]) if q.get("box") and hasattr(eng, "grab") else eng.predict(rgb, q.get("points", []), q.get("box"))
            full = None
            if q.get("box") and hasattr(eng, "grab") and max(q["box"][2] - q["box"][0], q["box"][3] - q["box"][1]) < 1.6 * close.SMALL:
                big = next(iter(FrameStream(info, pts, f, f, 1, (info["width"], info["height"]), "rgb24", queue_size=1)))[1]
                full = close.outline(eng, big, q["box"])
                m = cv2.resize(full, mask_size(info), interpolation=cv2.INTER_AREA)
                full = full if close.is_small(full) else None
            if not (m > 127).any():
                raise StudioError("nothing_selected", "Nothing was selected there.", "Draw the box a little larger around the object.")
        for x in p.layers():  # it has a mask already
            old = MaskFiles(p, x.id).read(f) if x.id != layer.id and not x.invert else None
            if old is not None and old.shape == m.shape and ((old > 127) & (m > 127)).sum() > 0.7 * ((old > 127) | (m > 127)).sum():
                p.data["layers"] = [d for d in p.data["layers"] if d["id"] != layer.id]
                layer, q = x, {**q, "layer": x.id}
                break
        else:
            MaskFiles(p, layer.id).write(f, m, key=True)
    files = MaskFiles(p, layer.id)
    lo, hi = p.frame_range
    if not q.get("layer") and full is not None:
        close.follow_close(eng, info, pts, files, f, full, lo, hi, ctx)
        layer.engine, layer.keyframes = eng.id, files.keys()
        p.put_layer(layer)
        if len(files.frames()) < 10:
            raise StudioError("too_short", "The object was lost after a few frames.", "Draw the box on a frame where it is larger and fully visible.")
    have = [f for f in files.frames() if lo <= f <= hi]
    if len(have) < hi - lo + 1 and len(have) <= 10:
        propagate(p, layer.id, info, pts, lo, hi, q.get("engine", "auto"), None, ctx, until_gone=20)
        layer = p.layer(layer.id)
    name = q.get("name") or (layer.name if q.get("layer") else _called(p, layer.id, files.keys()[0]))
    if not q.get("layer"):
        used = {x.name for x in p.layers()}
        n, base = 2, name
        while name in used:
            name, n = f"{base} {n}", n + 1
        layer.name = name
        p.put_layer(layer)
    d = move.track(p, info, pts, s, a, layer, name, q.get("stands", "auto"), ctx, p.data["depth"]["model"])
    out = {"move": d}
    if q.get("export"):  # asked for from Blender: only this part of the export is written anew
        from studio.export.exporter import export_moves
        with ctx.stage("Sending it to Blender"):
            export_moves(p, Path(q["export"]), ctx)
    return out


# ------------------------------------------------------------------ output
def export(p: Project, q: dict, ctx: JobContext) -> dict:
    from studio.export.exporter import export_scene
    target = Path(q.get("target") or p.path("exports", "blender"))
    if p.data["depth"].get("active") and p.data["active_solve"] and "depth" in p.data["export"]["include"]:
        meta = read_json(p.path(p.data["depth"]["active"], "depth.json"), {})
        if meta and meta.get("solve") != p.data["active_solve"]:
            align_depth(p, {}, ctx)
    man = export_scene(p, target, ctx)
    return {"export": {"path": str(target), "frames": man["timing"]["frame_count"], "masks": len(man["masks"]),
                       "occluders": len(man["occluders"]), "depth": bool(man["depth"]), "moves": len(man["moves"]), "model": (man["model"] or {}).get("count", 0), "points": (man["points"] or {}).get("count", 0)}}


def download_model(p: Project | None, q: dict, ctx: JobContext) -> dict:
    from studio.ai.models import download
    with ctx.stage("Downloading model"):
        download(q["model"], lambda f, m: ctx.progress(f, m), lambda: ctx.cancelled)
    _engines.clear()
    from studio.depth.estimator import open_model
    open_model.cache_clear()
    return {"model": q["model"]}


def install_addon(p: Project | None, q: dict, ctx: JobContext) -> dict:
    from studio.export import blender
    with ctx.stage("Looking for Blender"):
        found = blender.find()
    if not found:
        raise StudioError("blender_missing", "Blender 4.2 or newer was not found on this computer.",
                          "Install it from blender.org, or install the add-on file by hand in Blender's preferences.")
    v, exe = found[0]
    with ctx.stage("Installing the add-on"):
        blender.install_addon(exe)
    return {"addon": {"blender": f"{v[0]}.{v[1]}"}}


def benchmark(p: Project | None, q: dict, ctx: JobContext) -> dict:
    from studio.diagnostics.benchmark import run_benchmark
    return {"benchmark": run_benchmark(ctx, quick=q.get("quick", True))}


def auto(p: Project, q: dict, ctx: JobContext) -> dict:
    """One click from footage to a scene ready for masking: track, solve and, when the model is there, depth."""
    from studio.ai.models import is_installed
    from studio.ai.runtime import available
    out = solve(p, q, ctx)
    apply_result(p, out, save=False)
    if q.get("depth", True) and out["solve"]["kind"] in ("free", "zoom"):
        if available() and is_installed(p.data["depth"]["model"]):
            out.update(depth(p, {}, ctx))
        else:
            ctx.warn("depth_skipped", "Depth was skipped because its model is not installed.", "Download it in Diagnostics. Masks work without it.")
    return out


def track_shots(p: Project, q: dict, ctx: JobContext) -> dict:
    from studio.jobs.shots import track_shots as run
    return run(p, q, ctx)


JOBS = {f.__name__: f for f in (import_media, make_proxy, track, solve, track_point, mask_predict, mask_suggest, mask_propagate,
                                depth, align_depth, build_scene, mask_object, track_move, correct_scene, export, download_model, install_addon, benchmark, auto, track_shots)}


def apply_result(p: Project, r: dict, save: bool = True) -> None:
    """Record a job result in the project."""
    d = p.data
    if "media" in r:
        d["media"], d["range"] = r["media"], None
        d["solves"], d["active_solve"], d["alignment"] = [], None, None
        d["depth"]["active"] = None
        d["model"] = {"active": None}
        d["corrections"] = []
        d["track_edits"] = {"disabled": [], "added": []}
    if "proxy" in r:
        d["media"]["proxy"] = r["proxy"]
    if "tracks" in r:
        if d["track_edits"].get("key") != r["tracks"]["key"]:
            d["track_edits"]["disabled"] = []  # ids belong to one set of tracks
        d["track_edits"]["key"] = r["tracks"]["key"]
        d["tracks"] = r["tracks"]["key"]
    if "solve" in r:
        d["solves"].append(r["solve"])
        activate_solve(p, r["solve"]["id"])
    if "point" in r:
        d["track_edits"]["added"].append(r["point"])
    for y in r.get("layers", []):
        x = p.layer(y["id"])
        x.engine, x.keyframes = y["engine"], y["keyframes"]
        p.put_layer(x)
    if "depth" in r:
        d["depth"].update(active=r["depth"]["active"], model=r["depth"]["model"])
    if "shots" in r:
        d["range"] = r["shots"]["range"]
    if "corrected" in r:
        d["corrections"].append(r["corrected"]["correction"])
    if "move" in r:
        from studio.motion.move import adopt_layers
        adopt_layers(p)
    if isinstance(r.get("model"), dict):
        old = r["model"].get("replaces")
        d["model"] = {"active": r["model"]["active"]}
        if "model" not in d["export"]["include"]:  # projects from before 0.2
            d["export"]["include"].append("model")
        if old and old != r["model"]["active"] and old.startswith("cache/model/"):
            shutil.rmtree(p.path(old), ignore_errors=True)
    if save:
        p.save()


def activate_solve(p: Project, solve_id: str) -> None:
    """Switch to a solve together with its own scene alignment."""
    keep_alignment(p)
    e = next(s for s in p.data["solves"] if s["id"] == solve_id)
    p.data["active_solve"] = solve_id
    p.data["alignment"] = e["alignment"]
    p.data["scene"] = {"metric": e.get("metric", False), "scale_note": e.get("scale_note", ""),
                       "floor": e.get("floor", "detected floor" in e.get("scale_note", ""))}


def keep_alignment(p: Project) -> None:
    """Store the current alignment with the active solve, so switching back restores it."""
    for s in p.data["solves"]:
        if s["id"] == p.data["active_solve"] and p.data["alignment"]:
            s["alignment"], s["metric"] = p.data["alignment"], p.data["scene"]["metric"]
            s["scale_note"] = p.data["scene"].get("scale_note", "")
            s["floor"] = p.data["scene"].get("floor", False)
