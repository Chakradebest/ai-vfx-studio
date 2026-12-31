"""Write a scene folder that the Blender add-on (or any other tool) can read.

    scene.json                manifest, written last, so a partial export is never mistaken for a finished one
    data/camera.npz           frames, matrix_world, lens_mm, focal_px, status, error_px
    data/frame_map.npz        export_frame, source_frame, seconds
    data/points.npz / .ply    sparse point cloud in scene units
    data/reference.npz        points and the pixels they must project to, for verification
    data/distance_<layer>.npy distance of a mask layer from the camera per frame
    masks/<layer>/<frame>.png, depth/<frame>.exr, plate/..., occluders/<layer>.npz, lens/*.exr
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from studio import __version__
from studio.compositing.matte import MaskFiles, finish, mask_size
from studio.compositing.occlusion import (
    distance_map,
    layer_distance,
    layer_points,
    make_occluder,
    on_surface,
)
from studio.core.camera import Intrinsics, to_blender_camera
from studio.core.errors import StudioError
from studio.core.transforms import apply_similarity, cv_poses_to_blender, decompose_similarity
from studio.depth.align import to_scene_depth, visible_points
from studio.jobs.context import JobContext
from studio.media.ffmpeg import has_encoder, popen, tool
from studio.media.images import read_exr, write_exr, write_png
from studio.media.stream import FrameStream, fit_size
from studio.reconstruction.pointcloud import write_ply
from studio.schemas import exchange
from studio.storage.files import read_json, write_json
from studio.storage.project import Project
from studio.tracking.solver import STATUS_NAMES, UNSOLVED, Solve

DISTORTION_LIMIT_PX = 0.5  # below this the lens is treated as distortion free


def needs_plate(info: dict, k: Intrinsics) -> str | None:
    """Why the original file cannot be used directly in Blender, or None when it can."""
    if k.max_distortion_px() * 1920 / info["width"] > DISTORTION_LIMIT_PX:
        return "The lens distortion has to be removed."
    if info["kind"] == "sequence":
        return "Image sequences are renumbered for Blender."
    if info["vfr"]:
        return "The frame rate varies, which Blender cannot play in sync."
    if info["rotation"]:
        return "The footage is stored rotated."
    if abs(info["pixel_aspect"] - 1) > 1e-3:
        return "The pixels are not square."
    return None


def check(project: Project) -> list[dict]:
    """Problems and notes before exporting. level is error, warning or info."""
    out = []

    def add(level, text, hint=""):
        out.append({"level": level, "text": text, "hint": hint})

    try:
        project.media_path()
    except StudioError as e:
        add("error", e.message, e.hint)
        return out
    if not project.data["active_solve"]:
        add("error", "There is no camera solve yet.", "Run Track and solve in the Tracking workspace.")
        return out
    try:
        s = Solve(project.solve_dir(project.data["active_solve"]))
    except StudioError as e:
        add("error", e.message, e.hint)
        return out
    a, b = project.frame_range
    if s.frames[0] > a or s.frames[-1] < b:
        add("warning", f"The solve covers frames {s.frames[0]}–{s.frames[-1]}, the range is {a}–{b}.",
            "Only solved frames are exported. Solve again to cover the new range.")
    n = int((s.status == UNSOLVED).sum())
    if n:
        add("warning", f"{n} frames are not solved. The camera holds still or drifts there.", "Shorten the range.")
    if s.meta["metrics"]["quality"] == "poor":
        add("warning", "The solve quality is poor. Objects will slide against the footage.")
    if s.meta["kind"] in ("tripod", "static"):
        add("info", "This is a tripod solve: point positions and camera distance are not real.")
    if not project.data["scene"]["metric"]:
        add("info", "Scene scale is an assumption. Set a known distance in Scene for real units.")
    if not project.data["scene"].get("floor", True) and s.meta["kind"] in ("free", "zoom"):
        add("warning", "The ground is a guess, because no floor was found.", "Set it in Scene, or use Place on footage in Blender, so objects do not slide.")
    info = project.media
    why = needs_plate(info, s.k)
    if why and "plate" in project.data["export"]["include"]:
        add("info", f"{why} A corrected copy of the footage will be written.")
    lo, hi = max(a, int(s.frames[0])), min(b, int(s.frames[-1]))
    for x in project.layers():
        if not x.occluder:
            continue
        have = set(MaskFiles(project, x.id).frames())
        miss = sum(1 for f in range(lo, hi + 1) if f not in have)
        if not have:
            add("warning", f"“{x.name}” has no mask yet and will be left out.", "Draw or propagate it in Masking.")
        elif miss:
            add("warning", f"“{x.name}” is missing on {miss} frames, which will be empty.", "Propagate it over the whole range.")
    return out


def _key(**what) -> str:
    """Identity of a part of an export. The same key means the files of the last export are still right."""
    from studio.storage.files import stable_hash
    return stable_hash(what)


def _keep(old: dict | None, key: str, target: Path, tmp: Path, folder: str, pattern: str = "*") -> bool:
    """Take the files of the last export over when nothing they depend on has changed. The footage of an open Blender could not be replaced anyway."""
    if not old or old.get("made") != key:
        return False
    files = [f for f in (target / folder).glob(pattern) if f.is_file()]
    if not files:
        return False
    try:
        (tmp / folder).mkdir(parents=True, exist_ok=True)
        for f in files:
            os.link(f, tmp / folder / f.name)
    except OSError:  # no links on this disk
        shutil.rmtree(tmp / folder, ignore_errors=True)
        return False
    return True


def _encode_plate(info, pts, first, last, k: Intrinsics, mode: str, out: Path, ctx: JobContext) -> dict:
    """Write the footage without lens distortion, one frame per source frame."""
    w, h = info["width"], info["height"]
    maps = None
    if k.has_distortion:
        maps = cv2.convertMaps(*k.undistort_map(), cv2.CV_16SC2)
    deep = mode == "prores"
    # The usual 8-bit footage keeps its color planes: faster, and no color is ever converted.
    planes = mode == "h264" and info["kind"] == "video" and info.get("pix_fmt") in ("yuv420p", "yuvj420p", "nv12") and not info["rotation"] and not (w % 2 or h % 2)
    s = FrameStream(info, pts, first, last, size=(w, h), pix="rgb48" if deep else "yuv420p" if planes else "rgb24", queue_size=6)
    half = cv2.convertMaps(*k.undistort_map(w // 2, h // 2), cv2.CV_16SC2) if planes and maps else None
    out.mkdir(parents=True, exist_ok=True)

    def fix(item):
        f, img = item
        if maps and planes:
            c = img[h:].reshape(2, h // 2, w // 2)
            out = np.empty_like(img)
            out[:h] = cv2.remap(img[:h], *maps, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            for i in (0, 1):
                out[h:].reshape(2, h // 2, w // 2)[i] = cv2.remap(c[i], *half, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            img = out
        elif maps:
            img = cv2.remap(img, *maps, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        return f, img

    if mode == "png":
        n = 0
        with ThreadPoolExecutor(8) as ex:
            pend = []
            for item in s:
                ctx.check()
                pend.append(ex.submit(lambda it: write_png(out / f"{it[0]:06d}.png", fix(it)[1]), item))
                if len(pend) >= 16:
                    pend.pop(0).result()
                n += 1
                ctx.progress(n / len(s), f"Frame {item[0]}")
            for p in pend:
                p.result()
        return {"kind": "sequence", "path": "plate/{frame:06d}.png"}
    name = "plate.mov" if deep else "plate.mp4"
    if deep:
        enc = ["-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0"]
        fmt = "yuv422p10le"
    elif has_encoder("h264_nvenc") and w <= 4096:
        enc, fmt = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "constqp", "-qp", "12", "-g", "12", "-bf", "0"], "yuv420p"
    else:
        enc, fmt = ["-c:v", "libx264", "-preset", "fast", "-crf", "10", "-g", "12", "-bf", "0"], "yuv420p"
    fps = f"{info['fps_num']}/{info['fps_den']}"
    if planes:  # the copy says about its colors what the original says; said of the input too, or FFmpeg would convert
        c = info["color"]
        tags = [x for o, v in (("-colorspace", c.get("space")), ("-color_primaries", c.get("primaries")), ("-color_trc", c.get("transfer")), ("-color_range", c.get("range"))) if v for x in (o, v)]
    else:
        tags = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    p = popen([tool("ffmpeg"), "-y", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb48le" if deep else "yuv420p" if planes else "rgb24",
               "-s", f"{w}x{h}", "-r", fps, *(tags if planes else []), "-i", "pipe:0", *([] if planes else ["-vf", f"scale=out_color_matrix=bt709:out_range=tv,format={fmt}"]), *enc, *tags, str(out / name)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        with ThreadPoolExecutor(6) as ex:  # removing the distortion of 4K frames is the slow part
            waiting, n = deque(), 0

            def write_next() -> None:
                nonlocal n
                f, img = waiting.popleft().result()
                p.stdin.write(memoryview(np.ascontiguousarray(img)).cast("B"))
                n += 1
                ctx.progress(n / len(s), f"Frame {f}")

            for item in s:
                ctx.check()
                waiting.append(ex.submit(fix, item))
                if len(waiting) >= 8:
                    write_next()
            while waiting:
                write_next()
        p.stdin.close()
        err = p.stderr.read()
        if p.wait():
            raise StudioError("plate_failed", "The corrected footage could not be written.", "Check free disk space.",
                              {"ffmpeg": err.decode(errors="replace")[-400:]})
    except OSError as e:
        raise StudioError("plate_failed", "The corrected footage could not be written.", "Check free disk space.",
                          {"error": str(e)}) from e
    finally:
        s.close()
        if p.poll() is None:
            p.kill()
        p.wait()
    return {"kind": "movie", "path": f"plate/{name}", "frame_offset": 0}


def export_scene(project: Project, target: Path, ctx: JobContext | None = None) -> dict:
    ctx = ctx or JobContext()
    target = Path(target)
    problems = [c for c in check(project) if c["level"] == "error"]
    if problems:
        raise StudioError("not_ready", problems[0]["text"], problems[0]["hint"])
    old = read_json(target / exchange.MANIFEST_NAME) if target.exists() else None
    if target.exists() and any(target.iterdir()) and (old or {}).get("schema") != exchange.SCHEMA:
        raise StudioError("export_folder", "This folder already contains other files.",
                          "Choose an empty folder or a folder with an earlier export.")
    opts = project.data["export"]
    inc = set(opts["include"])
    info = dict(project.media, path=str(project.media_path()))
    with np.load(project.path("media", "index.npz")) as z:
        pts = z["pts"]
    solve = Solve(project.solve_dir(project.data["active_solve"]))
    ra, rb = project.frame_range
    first, last = max(ra, int(solve.frames[0])), min(rb, int(solve.frames[-1]))
    if last < first:
        raise StudioError("range_outside", "The frame range does not overlap the solve.", "Solve again for this range.")
    sel = slice(first - int(solve.frames[0]), last - int(solve.frames[0]) + 1)
    n = last - first + 1
    start = int(opts.get("frame_start", 1))
    exp = lambda f: f - first + start  # noqa: E731
    align = np.array(project.data["alignment"]) if project.data["alignment"] else np.eye(4)
    scale = decompose_similarity(align)[0]
    k = solve.k
    undist = k.max_distortion_px() * 1920 / info["width"] > DISTORTION_LIMIT_PX
    pin = k.pinhole()
    sensor = float(project.data["camera"].get("sensor_width_mm") or 36.0)
    bc = to_blender_camera(pin, sensor)

    tmp = target.with_name(f".{target.name}.partial")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "data").mkdir(parents=True)
    try:
        with ctx.stage("Exporting camera"):
            mw = cv_poses_to_blender(solve.r[sel], solve.t[sel], align)
            ef = np.arange(start, start + n)
            np.savez(tmp / "data/camera.npz", frames=ef, matrix_world=mw, focal_px=solve.focal[sel],
                     lens_mm=solve.focal[sel] * sensor / info["width"], status=solve.status[sel], error_px=solve.error[sel])
            np.savez(tmp / "data/frame_map.npz", export_frame=ef, source_frame=np.arange(first, last + 1), seconds=pts[first:last + 1])
            world = apply_similarity(align, solve.xyz)
            _write_reference(tmp / "data/reference.npz", solve, info, pin, align, first, last, exp)
        man = {
            "schema": exchange.SCHEMA, "schema_version": exchange.SCHEMA_VERSION,
            "project": {"id": project.data["id"], "name": project.name},
            "generator": {"name": "AI Motion Tracking & Blender VFX Studio", "version": __version__, "exported": time.time()},
            "source": {key: info.get(key) for key in ("fingerprint", "width", "height", "codec", "pix_fmt", "color", "vfr",
                                                       "time_base", "timecode", "rotation", "camera_make", "camera_model", "lens_model")}
            | {"file_name": Path(info["path"]).name, "frame_count": info["frame_count"], "first_frame": first, "last_frame": last},
            "timing": {"fps_num": info["fps_num"], "fps_den": info["fps_den"], "frame_count": n, "frame_start": start,
                       "variable_source_rate": bool(info["vfr"]), "frame_map": "data/frame_map.npz"},
            "camera": {"file": "data/camera.npz", "width": info["width"], "height": info["height"], "fx": pin.fx, "fy": pin.fy,
                       "cx": pin.cx, "cy": pin.cy, "lens_mm": bc.lens_mm, "sensor_width_mm": sensor, "sensor_fit": "HORIZONTAL",
                       "shift_x": bc.shift_x, "shift_y": bc.shift_y, "pixel_aspect_x": bc.pixel_aspect_x,
                       "pixel_aspect_y": bc.pixel_aspect_y, "variable_focal": solve.meta["zoom"],
                       "focal_confidence": solve.meta["focal_confidence"], "focal_uncertainty": solve.meta["focal_uncertainty"]},
            "distortion": {"model": "brown", "k1": k.k1, "k2": k.k2, "p1": k.p1, "p2": k.p2, "removed_from_plate": undist,
                           "max_displacement_px": k.max_distortion_px()},
            "conventions": exchange.CONVENTIONS,
            "scene": {"metric": bool(project.data["scene"]["metric"]), "scale_note": project.data["scene"].get("scale_note", ""),
                      "floor": bool(project.data["scene"].get("floor", "detected floor" in project.data["scene"].get("scale_note", ""))),
                      "solver_to_scene": align.tolist(), "kind": solve.meta["kind"], "typical_distance": _typical(solve, scale)},
            "points": None, "plate": None, "masks": [], "depth": None, "occluders": [], "model": None, "moves": [],
            "solve": {"id": solve.meta["id"], "metrics": solve.meta["metrics"], "warnings": solve.meta["warnings"],
                      "status_codes": {str(a): b for a, b in STATUS_NAMES.items()}},
            "models": [], "settings": {"tracking": project.data["tracking"], "camera": project.data["camera"]},
            "reference": "data/reference.npz",
        }
        if "points" in inc:
            with ctx.stage("Exporting points"):
                colors = _object_colors(project, solve, world, align)
                np.savez(tmp / "data/points.npz", xyz=world.astype(np.float32), rgb=solve.rgb, confidence=solve.conf.astype(np.float32),
                         **({} if colors is None else {"object_rgb": colors}), error_px=solve.point_err.astype(np.float32), track_length=solve.length)
                write_ply(tmp / "data/points.ply", world, solve.rgb, solve.conf, solve.point_err)
                man["points"] = {"file": "data/points.npz", "ply": "data/points.ply", "count": len(world)}
        if undist:
            with ctx.stage("Exporting lens maps"):
                (tmp / "lens").mkdir()
                for name, (mx, my) in (("undistort", k.undistort_map()), ("redistort", k.redistort_map())):
                    # ST map: normalized source position for every pixel, origin at the bottom left.
                    write_exr(tmp / f"lens/{name}.exr", {"R": (mx + 0.5) / k.width, "G": 1 - (my + 0.5) / k.height,
                                                          "B": np.zeros_like(mx)})
                man["distortion"]["st_maps"] = {"undistort": "lens/undistort.exr", "redistort": "lens/redistort.exr"}
        if "plate" in inc:
            why = needs_plate(info, k)
            mode = opts.get("plate", "auto")
            if mode in ("auto", "source") and not why:
                man["plate"] = {"kind": "movie", "path": info["path"], "external": True, "undistorted": True, "frame_offset": first}
            else:
                if mode in ("auto", "source"):
                    mode = "prores" if "10" in (info.get("pix_fmt") or "") or "12" in (info.get("pix_fmt") or "") else "h264"
                kk = k if undist else pin
                made = _key(source=info["fingerprint"]["value"], range=[first, last, start], mode=mode, lens=kk.to_dict())
                last_plate = (old or {}).get("plate")
                if _keep(last_plate, made, target, tmp, "plate"):
                    man["plate"] = last_plate
                    mode = "kept"
                with ctx.stage("Writing footage") if mode != "kept" else contextlib.nullcontext():
                    if mode != "kept":
                        man["plate"] = _encode_plate(info, pts, first, last, kk, mode, tmp / "plate", ctx) | {"undistorted": True, "made": made}
                    if mode == "png":
                        for f in sorted((tmp / "plate").glob("*.png"), reverse=exp(0) > 0):
                            f.rename(f.with_name(f"{exp(int(f.stem)):06d}.png"))
        if "masks" in inc or "occluders" in inc:
            _export_layers(project, solve, info, pts, tmp, man, inc, first, last, exp, align, scale, undist, ctx, old=(target, old))
        if "depth" in inc and project.data["depth"].get("active"):
            _export_depth(project, solve, info, tmp, man, first, last, exp, scale, undist, ctx, (target, old))
        if "model" in inc and project.data.get("model", {}).get("active"):
            _export_model(project, tmp, man, align, ctx)
        _write_moves(project, solve, tmp, man, first, last, exp, align)
        write_json(tmp / exchange.MANIFEST_NAME, man)
        write_json(tmp / exchange.LINK_NAME, _link(project, info))
        bad = exchange.validate(man, str(tmp))
        if bad:
            raise StudioError("export_invalid", "The export did not pass its own validation.", "Please report this.", {"problems": bad})
        with ctx.stage("Finishing"):
            _publish(tmp, target)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return man


def _typical(solve: Solve, scale: float) -> float:
    i = len(solve.frames) // 2
    z = solve.xyz @ solve.r[i][2] + solve.t[i][2]
    z = z[z > 0]
    return float(np.median(z) * scale) if len(z) else 10.0


def _write_reference(path: Path, solve: Solve, info: dict, pin: Intrinsics, align, first, last, exp, frames=12, per=60) -> None:
    """Expected pixels in the undistorted image, computed straight from the solver pose."""
    ff, xx, uu = [], [], []
    rng = np.random.default_rng(0)
    for f in np.unique(np.linspace(first, last, frames).astype(int)):
        i = solve.index(int(f))
        idx, _, _ = visible_points(solve, i, info["width"], info["height"], 0.3)
        if len(idx) > per:
            idx = rng.choice(idx, per, replace=False)
        uv = solve.intrinsics(i).pinhole().project(solve.r[i], solve.t[i], solve.xyz[idx])
        ff.append(np.full(len(idx), exp(int(f)))), xx.append(apply_similarity(align, solve.xyz[idx])), uu.append(uv)
    np.savez(path, frame=np.concatenate(ff), xyz=np.concatenate(xx), uv=np.concatenate(uu))


def _export_layers(project, solve, info, pts, tmp, man, inc, first, last, exp, align, scale, undist, ctx, only: set | None = None, old: tuple | None = None) -> None:
    from studio.motion.move import load, moves
    layers = [x for x in project.layers() if x.occluder and MaskFiles(project, x.id).frames() and (only is None or x.id in only)]
    moving = {d["layer"]["id"]: load(project, d, align) for d in moves(project, solve.meta["id"])}
    scene = _model_surface(project, align) if any(x.id not in moving for x in layers) else None
    order = {x.id: i for i, x in enumerate(project.layers())}
    model = None
    if any(x.exclude_from_tracking for x in layers) and (rel := (project.data.get("model") or {}).get("active")) and (project.path(rel) / "objects.json").exists():
        from studio.scene.build import load as load_model
        model = load_model(project.path(rel), align)
        model = model if model[1]["solve"] == solve.meta["id"] else None
    for x in layers:
        files = MaskFiles(project, x.id)
        path = moving.get(x.id)
        idx = layer_points(solve, files, x, info) if path is None else np.zeros(0, int)
        own = on_surface(solve, files, x, info, scene[0]) if scene and path is None else np.zeros(0, bool)
        if "masks" in inc:
            look = {k: v for k, v in x.__dict__.items() if k in ("feather", "expand", "refine_edges", "invert")}
            made = _key(files=files.signature(), look=look, range=[first, last, exp(first)], lens=solve.k.to_dict() if undist else None)
            before = next((m for m in ((old[1] or {}).get("masks") or []) if m["id"] == x.id), None) if old else None
            if not (before and _keep(before, made, old[0], tmp, f"masks/{x.id}", "[0-9]*.png")):
                _export_masks(project, solve, info, pts, tmp, x, files, first, last, exp, undist, ctx)
            entry = {"id": x.id, "name": x.name, "pattern": f"masks/{x.id}/{{frame:06d}}.png", "order": order[x.id],
                     "color": x.color, "depth_mode": "front", "model": x.engine, "made": made}
            if path is not None and x.depth_mode == "auto":
                entry.update(_moving_distance(solve, info, path, align, tmp, x, first, last, exp, scale, ctx))
            who = None
            if path is None and x.exclude_from_tracking and not x.invert:
                who = _standing(project, solve, info, align, files, model)
            if who is not None:
                np.savez(tmp / f"data/solid_{x.id}.npz", frames=np.array([exp(int(f)) for f in who["frames"]]), middle=who["middle"], half=who["half"], turn=who["turn"], foot=who["foot"])
                entry["solid"] = f"data/solid_{x.id}.npz"
                if x.depth_mode == "auto":
                    from studio.motion.person import solver_distance
                    z = solver_distance(who, solve, align)
                    np.save(tmp / f"data/distance_{x.id}.npy", (z[first - int(solve.frames[0]):last - int(solve.frames[0]) + 1] * scale).astype(np.float32))
                    entry.update(depth_mode="distance", distance_file=f"data/distance_{x.id}.npy", distance_source="feet", distance_points=len(who["frames"]))
            dist = layer_distance(solve, idx, x) if (path is None and who is None) or x.depth_mode != "auto" else None
            if dist is None and who is None and x.depth_mode == "auto" and own.sum() >= 20:
                dist = layer_distance(solve, idx, x, scene[0][own])
            if dist:
                v = dist["distance"][first - int(solve.frames[0]):last - int(solve.frames[0]) + 1] * scale
                np.save(tmp / f"data/distance_{x.id}.npy", v.astype(np.float32))
                entry.update(depth_mode="distance", distance_file=f"data/distance_{x.id}.npy",
                             distance_source=dist["source"], distance_points=dist["points"])
                if dist["source"] != "manual":
                    p, gap = (scene[0][own], scene[2]) if own.sum() >= 200 else (solve.xyz[idx], 0.0)
                    if len(p) >= 40:
                        entry["distance_map"] = _export_distance(solve, info, lambda f, p=p: p, gap, dist["distance"], tmp, x, first, last, exp, scale, ctx)
            elif x.depth_mode == "auto" and path is None and who is None:
                ctx.warn(f"no_distance_{x.id}", f"“{x.name}” has too few solved points to know its distance.",
                         "It will cover every 3D object in Blender. Set its distance there or in Masking.")
            man["masks"].append(entry)
            if x.engine and x.engine not in [m["id"] for m in man["models"]]:
                man["models"].append({"id": x.engine, "use": "segmentation"})
        if "occluders" in inc and path is None:
            occ = None
            if own.sum() >= 200:  # its real shape
                f = scene[1][own[scene[1]].all(1)]
                used, f = np.unique(f, return_inverse=True)
                (tmp / "occluders").mkdir(exist_ok=True)
                np.savez(tmp / f"occluders/{x.id}.npz", vertices=apply_similarity(align, scene[0][used]).astype(np.float32), faces=f.reshape(-1, 3).astype(np.int32))
                man["occluders"].append({"id": x.id, "name": x.name, "file": f"occluders/{x.id}.npz", "points": len(used), "shape": "scene model"})
            else:
                occ = make_occluder(solve, files, x, info, idx)
            if occ:
                (tmp / "occluders").mkdir(exist_ok=True)
                np.savez(tmp / f"occluders/{x.id}.npz", vertices=apply_similarity(align, occ["vertices"]))
                man["occluders"].append({"id": x.id, "name": x.name, "file": f"occluders/{x.id}.npz", "points": occ["points"],
                                         "relative_residual": occ["residual"], "source_frame": occ["frame"]})
    man["masks"].sort(key=lambda m: m["order"])


def _standing(project, solve, info, align, files, model) -> dict | None:
    from studio.motion.locate import ground_of
    from studio.motion.person import stand
    fr = np.array([f for f in files.frames() if solve.frames[0] <= f <= solve.frames[-1]])
    return stand(info, solve, align, fr, files.read, ground_of(solve, align, model, bool(project.data["scene"].get("floor", False)))) if len(fr) else None


def _export_masks(project, solve, info, pts, tmp, x, files, first, last, exp, undist, ctx) -> None:
    w = info["width"]
    mw, mh = mask_size(info)
    with ctx.stage(f"Exporting mask “{x.name}”"):
        d = tmp / "masks" / x.id
        d.mkdir(parents=True, exist_ok=True)
        maps = solve.k.undistort_map(mw, mh) if undist else None
        done = [0]

        def one(job):
            f, rgb = job
            m = files.read(f)
            if m is None:
                m = np.full((mh, mw), 255 if x.invert else 0, np.uint8)
            m = finish(m, x, rgb, m.shape[1] / w)
            if maps:
                m = cv2.remap(m, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            if m.shape != (mh, mw):  # Blender enlarges it; a larger file would only play slower
                m = cv2.resize(m, (mw, mh), interpolation=cv2.INTER_LINEAR)
            write_png(d / f"{exp(f):06d}.png", m)
            done[0] += 1
            ctx.progress(done[0] / (last - first + 1), f"Frame {f}")

        src = FrameStream(info, pts, first, last, size=(mw, mh), pix="rgb24") if x.refine_edges \
            else ((f, None) for f in range(first, last + 1))
        with ThreadPoolExecutor(8) as ex:
            pend = []
            for job in src:
                ctx.check()
                pend.append(ex.submit(one, job))
                if len(pend) >= 24:
                    pend.pop(0).result()
            for p in pend:
                p.result()


def _moving_distance(solve, info, path: dict, align, tmp, x, first, last, exp, scale, ctx) -> dict:
    """How far away something is that moves: its measured shape, at its place on every frame."""
    back = np.linalg.inv(align)
    v = np.concatenate([path["vertices"], path["body_vertices"]])
    a, b, c = (path["vertices"][path["faces"][:, k]] for k in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    if len(v) < 400:  # a bare box has only corners
        rng = np.random.default_rng(0)
        k = rng.choice(len(area), 3000, p=area / area.sum())
        r = np.sort(rng.random((3000, 2)), 1)
        v = np.concatenate([v, a[k] * r[:, :1] + b[k] * (r[:, 1:] - r[:, :1]) + c[k] * (1 - r[:, 1:])])
    gap = 1.5 * float(np.sqrt(area.sum() / len(v)))
    n = len(path["frames"])

    def at(f: int) -> np.ndarray:
        i = int(np.clip(np.searchsorted(path["frames"], f), 0, n - 1))
        m = path["matrix"][i]
        return apply_similarity(back, v @ m[:3, :3].T + m[:3, 3])

    usual = np.empty(len(solve.frames))
    for j, f in enumerate(solve.frames):
        i = int(np.clip(np.searchsorted(path["frames"], f), 0, n - 1))
        p = apply_similarity(back, path["matrix"][i][None, :3, 3])[0]
        usual[j] = max(1e-3, solve.r[j, 2] @ p + solve.t[j, 2])
    np.save(tmp / f"data/distance_{x.id}.npy", (usual[first - int(solve.frames[0]):last - int(solve.frames[0]) + 1] * scale).astype(np.float32))
    return {"depth_mode": "distance", "distance_file": f"data/distance_{x.id}.npy", "distance_source": "movement", "distance_points": len(v),
            "distance_map": _export_distance(solve, info, at, gap / scale, usual, tmp, x, first, last, exp, scale, ctx)}


def _export_distance(solve, info, points_at, spacing, usual, tmp, x, first, last, exp, scale, ctx) -> dict:
    """Pictures of how far away the masked object is at every pixel."""
    w, h = fit_size(info["width"], info["height"], 480)
    d = tmp / "masks" / x.id / "distance"
    d.mkdir(parents=True)
    with ctx.stage(f"Measuring “{x.name}”"), ThreadPoolExecutor(8) as ex:
        def one(f):
            i = solve.index(f)
            z = distance_map(points_at(f), solve.r[i], solve.t[i], solve.intrinsics(i).pinhole(), spacing, (w, h))
            if z is None:
                z = np.full((h, w), usual[f - int(solve.frames[0])], np.float32)
            # A little farther, so that an object that touches the surface is not cut by the surface's own roughness.
            write_exr(d / f"{exp(f):06d}.exr", {"Y": np.minimum((z + 0.6 * spacing) * scale, 60000)}, half=True)

        for n, _ in enumerate(ex.map(one, range(first, last + 1)), 1):
            ctx.check()
            ctx.progress(n / (last - first + 1), f"Frame {first + n - 1}")
    return {"pattern": f"masks/{x.id}/distance/{{frame:06d}}.exr", "width": w, "height": h}


def _export_depth(project, solve, info, tmp, man, first, last, exp, scale, undist, ctx, old: tuple = (None, None)) -> None:
    folder = project.path(project.data["depth"]["active"])
    meta = read_json(folder / "depth.json")
    if meta is None or not (folder / "align.npz").exists():
        ctx.warn("depth_missing", "Depth has not been aligned to the current solve, so it was left out.", "Open Depth and align it.")
        return
    if meta.get("solve") != solve.meta["id"]:
        ctx.warn("depth_stale", "Depth was aligned to another solve, so it was left out.", "Align it again in Depth.")
        return
    with np.load(folder / "align.npz") as z:
        al = {k: z[k] for k in z.files}
    if not bool(al["aligned"]):
        ctx.warn("depth_unaligned", "Depth could not be tied to the scene and was left out.")
        return
    pos = {int(f): i for i, f in enumerate(al["frames"])}
    if any(f not in pos for f in range(first, last + 1)):
        ctx.warn("depth_range", "Depth does not cover the whole range, so it was left out.", "Run depth for the full range.")
        return
    far = 50 * _typical(solve, 1.0)
    mw, mh = mask_size(info)
    maps = solve.k.undistort_map(mw, mh) if undist else None
    made = _key(fit=(folder / "align.npz").stat().st_mtime_ns, folder=folder.name, scale=scale, range=[first, last, exp(first)], lens=solve.k.to_dict() if undist else None)
    kept = _keep((old[1] or {}).get("depth"), made, old[0], tmp, "depth")
    (tmp / "depth").mkdir(exist_ok=True)
    with ctx.stage("Exporting depth"):
        def one(f):
            pred = np.load(folder / "pred" / f"{f:06d}.npy")
            pred = cv2.resize(pred.astype(np.float32), (mw, mh), interpolation=cv2.INTER_LINEAR)
            if maps:
                pred = cv2.remap(pred, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            i = pos[f]
            z = to_scene_depth(pred, al["a"][i], al["b"][i], far) * scale
            write_exr(tmp / "depth" / f"{exp(f):06d}.exr", {"Y": np.minimum(z, 60000)}, half=True)

        with ThreadPoolExecutor(8) as ex:
            for n, _ in enumerate(ex.map(one, [] if kept else range(first, last + 1)), 1):
                ctx.check()
                ctx.progress(n / (last - first + 1), f"Frame {first + n - 1}")
    e = al["error"][np.isfinite(al["error"])]
    man["depth"] = {"made": made, "pattern": "depth/{frame:06d}.exr", "channel": "Y", "width": mw, "height": mh, "units": "scene",
                    "source": "monocular estimate scaled to the camera solve", "median_relative_error": float(np.median(e)) if len(e) else None,
                    "far": float(min(far * scale, 60000))}
    man["models"].append({"id": meta["model"], "use": "depth"})


def _model_surface(project, align) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Vertices, triangles and their size of the reconstructed scene in solver units, when there is one for the active solve."""
    rel = (project.data.get("model") or {}).get("active")
    if not rel or not (project.path(rel) / "objects.json").exists():
        return None
    from studio.scene.build import load
    a, meta = load(project.path(rel), align)
    if meta["solve"] != project.data["active_solve"]:
        return None
    guessed = [e["index"] for e in meta["objects"] if e.get("guessed")]
    used, f = np.unique(a["faces"][~np.isin(a["owner"], guessed)], return_inverse=True)
    return apply_similarity(np.linalg.inv(align), a["vertices"][used]), f.reshape(-1, 3), meta["voxel"] / decompose_similarity(align)[0]


def _export_light(folder: Path, tmp: Path, man: dict, align, meta: dict) -> None:
    """The light that was found when the scene was built, turned with the scene."""
    d = read_json(folder / "light.json")
    if not d:  # built before 0.3
        return
    m = np.asarray(align) @ np.linalg.inv(np.array(meta["alignment"]))
    r = m[:3, :3] / np.cbrt(np.linalg.det(m[:3, :3]))
    to = r @ np.array(d["to_sun"])
    man["light"] = {**{k: d[k] for k in ("kind", "sky", "sun", "softness", "sure")}, "source": d.get("source", ""), "to_sun": (to / np.linalg.norm(to)).tolist()}
    if (folder / "surroundings.exr").exists():
        (tmp / "light").mkdir(exist_ok=True)
        turn = np.arctan2(r[1, 0], r[0, 0])
        if abs(turn) < 1e-4:
            shutil.copyfile(folder / "surroundings.exr", tmp / "light/surroundings.exr")
        else:
            c = read_exr(folder / "surroundings.exr")
            write_exr(tmp / "light/surroundings.exr", {k: np.roll(c[k], -round(turn / (2 * np.pi) * c[k].shape[1]), 1) for k in "RGB"}, half=True)
        man["light"]["surroundings"] = "light/surroundings.exr"


def _object_colors(project, solve, world: np.ndarray, align) -> np.ndarray | None:
    """The color of the thing every solved point lies on, as in the studio."""
    from studio.scene.build import color_of, load
    rel = (project.data.get("model") or {}).get("active")
    names = None
    if rel and (project.path(rel) / "objects.json").exists():
        from studio.scene.correct import nearest_objects
        a, meta = load(project.path(rel), align)
        if meta["solve"] == solve.meta["id"]:
            kind = {e["index"]: e["kind"] for e in meta["objects"]}
            names = [kind.get(int(i)) for i in nearest_objects(world, a, meta)]
    if names is None and (solve.folder / "kinds.npy").exists():
        from studio.scene.objects import GROUPS
        g = np.load(solve.folder / "kinds.npy")
        names = [GROUPS[i] if i >= 0 else None for i in g] if len(g) == len(world) else None
    if names is None:
        return None
    table = {k: [int(color_of(k)[i:i + 2], 16) for i in (1, 3, 5)] for k in set(names) if k}
    return np.array([table.get(k, (150, 150, 155)) for k in names], np.uint8).reshape(-1, 3)


def _link(project: Project, info: dict) -> dict:
    """What only this computer needs to know: the project, the video with its sound, and the other shots of the same video."""
    from studio.jobs.shots import all_of
    others = []
    for d in all_of(project):
        q = project if d == project.root else Project.open(d)
        others.append({"name": q.name, "path": str(Path(q.data["export"].get("target") or q.path("exports", "blender")) / exchange.MANIFEST_NAME)})
    return {"project": str(project.root), "video": info["path"] if info["kind"] == "video" else None, "shots": others if len(others) > 1 else []}


def _write_moves(project, solve, tmp, man, first, last, exp, align) -> None:
    """Everything that moves by itself: where it is on every exported frame, and its shape."""
    from studio.motion.move import load, moves
    man["moves"] = []
    for d in moves(project, solve.meta["id"]):
        a = load(project, d, align)
        on = (a["frames"] >= first) & (a["frames"] <= last)
        if on.sum() < 2:
            continue
        out = tmp / "moves" / d["id"]
        (out / "stills").mkdir(parents=True)
        np.savez(out / "path.npz", frames=np.array([exp(int(f)) for f in a["frames"][on]]), matrix=a["matrix"][on])
        np.savez(out / "shape.npz", **{k: a[k] for k in ("vertices", "faces", "still", "uv", "rgb", "body_vertices", "body_faces")}, views=a["views"])
        for f in a["views"]:
            shutil.copyfile(project.path("moves", d["id"], "stills", f"{int(f):06d}.jpg"), out / "stills" / f"{int(f):06d}.jpg")
        man["moves"].append({"id": d["id"], "name": d["name"], "folder": f"moves/{d['id']}", "mask": d["layer"]["id"], "body": d["body"], "size": np.ptp(a["body_vertices"], axis=0).tolist(),
                             "error_px": d["facts"]["error_px"], "on_ground": d["facts"]["mode"] == "ground", "size_unsure": d["facts"]["size_unsure"]})


def export_moves(project: Project, target: Path, ctx: JobContext, layers: set | None = None) -> dict:
    """Bring an existing export up to date with the moving things and these mask layers, without writing the footage again."""
    man = read_json(Path(target) / exchange.MANIFEST_NAME)
    if not man or man.get("schema") != exchange.SCHEMA or man["project"]["id"] != project.data["id"]:
        raise StudioError("not_exported", "The export does not belong to this project.", "Export the project in the studio again.")
    solve = Solve(project.solve_dir(project.data["active_solve"]))
    align = np.array(project.data["alignment"]) if project.data["alignment"] else np.eye(4)
    if man["solve"]["id"] != solve.meta["id"] or np.abs(np.array(man["scene"]["solver_to_scene"]) - align).max() > 1e-6:
        raise StudioError("export_old", "The camera or the scene was changed since the last export.", "Export the project in the studio again.")
    info = dict(project.media, path=str(project.media_path()))
    with np.load(project.path("media", "index.npz")) as z:
        pts = z["pts"]
    first, last, start = man["source"]["first_frame"], man["source"]["last_frame"], man["timing"]["frame_start"]
    exp = lambda f: f - first + start  # noqa: E731
    target = Path(target)
    tmp = target.with_name(f".{target.name}.partial")
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "data").mkdir(parents=True)
    from studio.motion.move import adopt_layers, moves
    adopt_layers(project)
    try:
        ids = {d["layer"]["id"] for d in moves(project, solve.meta["id"])}
        ready = {m["id"] for m in man["masks"] if m.get("distance_source") == "movement"}
        new = {d["layer"]["id"] for d in moves(project, solve.meta["id"]) if d["layer"]["id"] not in ready or d["created"] > man["generator"]["exported"]} | (layers or set())
        here = {x.id for x in project.layers()}
        man["masks"] = [m for m in man["masks"] if m["id"] not in new and m["id"] in here]
        man["occluders"] = [m for m in man["occluders"] if m["id"] not in ids | new]
        _export_layers(project, solve, info, pts, tmp, man, {"masks"}, first, last, exp, align, decompose_similarity(align)[0], man["distortion"]["removed_from_plate"], ctx, new)
        _write_moves(project, solve, tmp, man, first, last, exp, align)
        if man.get("model") and project.data.get("model", {}).get("active"):
            _export_model(project, tmp, man, align, ctx)
        man["generator"] = {**man["generator"], "version": __version__, "exported": time.time()}
        write_json(tmp / exchange.MANIFEST_NAME, man)
        write_json(tmp / exchange.LINK_NAME, _link(project, info))
        _publish(tmp, target, whole=False)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return man


def _export_model(project, tmp, man, align, ctx) -> None:
    from studio.scene.build import load
    folder = project.path(project.data["model"]["active"])
    if not (folder / "objects.json").exists():
        ctx.warn("model_missing", "The scene model was not found and is left out.", "Build it again in Scene.")
        return
    with ctx.stage("Exporting the scene model"):
        a, meta = load(folder, align)
        if meta["solve"] != project.data["active_solve"]:
            ctx.warn("model_stale", "The scene model belongs to another solve and is left out.", "Build it again in Scene.")
            return
        meta["objects"] = [e for e in meta["objects"] if not e["hidden"]]
        on = np.isin(a["owner"], [e["index"] for e in meta["objects"]])
        from studio.motion.move import inside, moves
        from studio.motion.move import load as load_move
        things = [load_move(project, d, align) for d in moves(project, meta["solve"])]
        if things:  # it stood somewhere while it was filmed; there it would now stand twice
            on &= ~inside(a["vertices"], things, meta["voxel"])[a["faces"]].any(1)
        for k in ("faces", "owner", "still", "uv"):
            a[k] = a[k][on]
        meta["objects"] = [e for e in meta["objects"] if (a["owner"] == e["index"]).any()]
        (tmp / "model").mkdir()
        np.savez(tmp / "model/model.npz", **a)
        write_json(tmp / "model/objects.json", {k: meta[k] for k in ("views", "voxel", "objects")})
        shutil.copytree(folder / "stills", tmp / "model/stills")
        _export_light(folder, tmp, man, align, meta)
        man["model"] = {"voxel": meta["voxel"], "file": "model/model.npz", "objects": "model/objects.json", "stills": "model/stills", "count": len(meta["objects"]), "faces": int(on.sum())}


def _publish(tmp: Path, target: Path, whole: bool = True) -> None:
    """Move the finished export into place. Files the user added to the folder are left alone."""
    target.mkdir(parents=True, exist_ok=True)
    (target / exchange.MANIFEST_NAME).unlink(missing_ok=True)
    new = {f.relative_to(tmp) for f in tmp.rglob("*") if f.is_file()}
    try:
        for sub in ("masks", "depth", "plate") if whole else ():  # frames from an earlier, longer export
            for f in (target / sub).rglob("*"):
                if f.is_file() and re.fullmatch(r"\d{6}\.(png|exr)", f.name) and f.relative_to(target) not in new:
                    f.unlink()
        for rel in sorted(new, key=lambda r: r.name == exchange.MANIFEST_NAME):
            if (target / rel).exists() and (tmp / rel).stat().st_nlink > 1 and (target / rel).samefile(tmp / rel):
                continue  # taken over from the last export
            (target / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp / rel).replace(target / rel)
    except PermissionError as e:
        raise StudioError("export_locked", f"“{Path(e.filename or '').name}” is in use by another program.",
                          "Close the scene in Blender, or export to a new folder.") from e
