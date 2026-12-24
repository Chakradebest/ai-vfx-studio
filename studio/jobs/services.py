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
    from studio.media.probe import apply_index, build_index, probe
    from studio.media.scrub import FrameServer
    src = Path(q["path"])
    with ctx.stage("Reading metadata"):
        info = probe(src, float(q.get("sequence_fps") or 24))
    with ctx.stage("Indexing frames"):
        index = build_index(info, ctx.progress, lambda: ctx.cancelled)
        info = apply_index(info, index)
    copied = None
    if q.get("copy") and info["kind"] == "video":
        with ctx.stage("Copying footage"):
            dst = p.path("media", "source" + src.suffix.lower())
            _copy(src, dst, ctx)
            copied = str(dst.relative_to(p.root))
    p.path("media").mkdir(exist_ok=True)
    np.savez(p.path("media", "index.npz"), **index)
    info["relative"], info["copied"], info["proxy"] = _relative(Path(info["path"]), p.root), copied, None
    with ctx.stage("Making thumbnail"):
        srv = FrameServer(info, index["pts"], 480, 32)
        try:
            img = srv.get(info["frame_count"] // 2)
        finally:
            srv.close()
        cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))[1].tofile(p.path("media", "thumb.jpg"))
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
    meta["track_key"] = tr["key"]
    write_json(p.solve_dir(sid) / "solve.json", meta)
    entry = {k: meta[k] for k in ("id", "label", "created", "kind", "metrics", "focal_confidence", "focal_uncertainty",
                                  "seconds", "track_key", "settings")}
    entry.update(focal_px=meta["intrinsics"]["fx"], alignment=m.tolist(), scale_note=note["note"], metric=False, floor=note["ground"])
    if not note["ground"] and meta["kind"] in ("free", "zoom"):
        ctx.warn("no_floor", "No floor was found in this shot, so the ground in Blender is only a guess.",
                 "In Scene, pick three points on the ground and press Set as ground. Or use Place on footage in Blender.")
    return {"tracks": tr, "solve": entry}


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


def _frame_rgb(p: Project, frame: int) -> np.ndarray:
    from studio.media.stream import FrameStream
    info, pts = load_media(p)
    return next(iter(FrameStream(info, pts, frame, frame, 1, mask_size(info), "rgb24")))[1]


def mask_predict(p: Project, q: dict, ctx: JobContext) -> dict:
    """Mask for clicks and an optional box. Written as a preview; the user approves it before it is used."""
    with ctx.stage("Selecting object"):
        eng = engine_for(q.get("engine", "auto"))
        m = eng.predict(_frame_rgb(p, int(q["frame"])), q.get("points", []), q.get("box"))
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
    r = propagate(p, q["layer"], info, pts, a, b, q.get("engine", "auto"), q.get("step"), ctx)
    x = p.layer(q["layer"])
    return {"layer": {"id": x.id, "engine": x.engine, "keyframes": MaskFiles(p, x.id).keys()}, "propagation": r}


# ------------------------------------------------------------------ depth
def depth(p: Project, q: dict, ctx: JobContext) -> dict:
    from studio.depth.estimator import run_depth
    info, pts = load_media(p)
    a, b = p.frame_range
    model, preset = q.get("model") or p.data["depth"]["model"], q.get("preset", "balanced")
    rel = f"cache/depth/{p.stage_key('depth', {'model': model, 'preset': preset})}"
    r = run_depth(info, pts, a, b, p.path(rel), model, preset, ctx)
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
                       "occluders": len(man["occluders"]), "depth": bool(man["depth"]), "points": (man["points"] or {}).get("count", 0)}}


def download_model(p: Project | None, q: dict, ctx: JobContext) -> dict:
    from studio.gpu.models import download
    with ctx.stage("Downloading model"):
        download(q["model"], lambda f, m: ctx.progress(f, m), lambda: ctx.cancelled)
    _engines.clear()
    return {"model": q["model"]}


def download_gpu(p: Project | None, q: dict, ctx: JobContext) -> dict:
    from studio.gpu.runtime import download
    with ctx.stage("Downloading GPU support"):
        download(lambda f, m: ctx.progress(f, m), lambda: ctx.cancelled)
    return {"gpu_runtime": True}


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
    from studio.gpu.models import ai_runtime, is_installed
    out = solve(p, q, ctx)
    apply_result(p, out, save=False)
    if q.get("depth", True) and out["solve"]["kind"] in ("free", "zoom"):
        if ai_runtime()["torch"] and is_installed(p.data["depth"]["model"]):
            out.update(depth(p, {}, ctx))
        else:
            ctx.warn("depth_skipped", "Depth was skipped because its model is not installed.", "Download it in Diagnostics. Masks work without it.")
    return out


JOBS = {f.__name__: f for f in (import_media, make_proxy, track, solve, track_point, mask_predict, mask_suggest, mask_propagate,
                                depth, align_depth, export, download_model, download_gpu, install_addon, benchmark, auto)}


def apply_result(p: Project, r: dict, save: bool = True) -> None:
    """Record a job result in the project."""
    d = p.data
    if "media" in r:
        d["media"], d["range"] = r["media"], None
        d["solves"], d["active_solve"], d["alignment"] = [], None, None
        d["depth"]["active"] = None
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
    if "layer" in r:
        x = p.layer(r["layer"]["id"])
        x.engine, x.keyframes = r["layer"]["engine"], r["layer"]["keyframes"]
        p.put_layer(x)
    if "depth" in r:
        d["depth"].update(active=r["depth"]["active"], model=r["depth"]["model"])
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
