"""Local monocular depth over a frame range, batched, resumable. Decoding, calculating and saving run at the same time."""

from __future__ import annotations

import functools
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from studio.ai.models import MODELS, require
from studio.ai.runtime import Graph, trusted
from studio.depth.align import fit_clip, fit_frame, visible_points
from studio.gpu.monitor import free_vram_mb
from studio.jobs.context import JobContext
from studio.media.stream import FrameStream
from studio.storage.files import read_json, write_json
from studio.tracking.solver import UNSOLVED, Solve

SHORT_SIDE = {"preview": 294, "balanced": 518, "high": 770}
MEAN, STD = np.float32([0.485, 0.456, 0.406]) * 255, np.float32([0.229, 0.224, 0.225]) * 255


def model_size(width: int, height: int, short: int) -> tuple[int, int]:
    s = short / min(width, height)
    return max(14, round(width * s / 14) * 14), max(14, round(height * s / 14) * 14)


def prepare(rgb: np.ndarray) -> np.ndarray:
    """uint8 pictures (N, H, W, 3) as the depth and lens models expect them."""
    return np.ascontiguousarray(((rgb.astype(np.float32) - MEAN) / STD).transpose(0, 3, 1, 2))


@functools.lru_cache(maxsize=2)  # preparing it takes the graphics driver seconds, sometimes much longer
def open_model(model_id: str, w: int, h: int, batch: int) -> Graph:
    """The depth model for one picture size. Whether the graphics card works for it is checked once, on a small picture."""
    f = require(model_id) / "model.onnx"
    x = prepare(np.random.default_rng(0).integers(0, 255, (1, 252, 448, 3), np.uint8))
    g = trusted(f"{model_id}/model", f, {"batch_size": 1, "height": 252, "width": 448}, {"pixel_values": x})
    return Graph(f, {"batch_size": batch if g.gpu else 1, "height": h, "width": w}, gpu=g.gpu is not None)


def run_depth(info: dict, pts, first: int, last: int, folder: Path, model_id: str = "depth-anything-v2-small",
              preset: str = "balanced", ctx: JobContext | None = None, batch: int | None = None, solve: Solve | None = None) -> dict:
    """Write pred/<frame>.npy (float16 relative inverse depth). Existing frames are kept, so a stopped run resumes.
    With a solve, every frame is fitted to it while it is still in memory, which saves reading it again."""
    ctx = ctx or JobContext()
    require(model_id)
    folder = Path(folder)
    (folder / "pred").mkdir(parents=True, exist_ok=True)
    w, h = model_size(info["width"], info["height"], SHORT_SIDE[preset])
    todo = [f for f in range(first, last + 1) if not (folder / "pred" / f"{f:06d}.npy").exists()]
    device, fits = None, {}
    fitting = solve is not None and solve.meta["kind"] in ("free", "zoom")
    if todo:
        free = free_vram_mb()
        want = batch or max(1, min(4, int((4 if free is None else (free - 1500) / 600) * (518 * 924) / (w * h))))
        with ctx.stage("Loading depth model"):
            net = open_model(model_id, w, h, want)
            device = "gpu" if net.gpu else "cpu"
            bs = want if net.gpu else 1
        need, total = set(todo), last - first + 1
        n = total - len(todo)

        def save(f: int, v: np.ndarray) -> None:
            tmp = folder / "pred" / f"{f:06d}.tmp.npy"
            np.save(tmp, v.astype(np.float16))
            tmp.replace(folder / "pred" / f"{f:06d}.npy")
            if fitting:
                i = solve.index(f)
                if solve.status[i] != UNSOLVED:
                    _, uv, z = visible_points(solve, i, info["width"], info["height"])
                    if r := fit_frame(v, uv, z, info["width"], info["height"]):
                        fits[f] = r

        with ctx.stage("Estimating depth"), ThreadPoolExecutor(6) as pool:
            ready: deque = deque()  # batches being prepared
            saving: deque = deque()

            def infer() -> None:
                nonlocal n
                frames, job = ready.popleft()
                x = job.result()
                if len(x) < bs:  # the model has one fixed batch size
                    x = np.concatenate([x, np.repeat(x[-1:], bs - len(x), 0)])
                d = net(pixel_values=x)["predicted_depth"]
                for f, v in zip(frames, d):
                    saving.append(pool.submit(save, f, v))
                while len(saving) > 4 * bs:
                    saving.popleft().result()
                n += len(frames)
                ctx.progress(n / total, f"Frame {frames[-1]}", frame=frames[-1])

            buf: list = []

            def push() -> None:
                ready.append(([f for f, _ in buf], pool.submit(lambda p: prepare(np.stack(p)), [i for _, i in buf])))
                buf.clear()

            for f, img in FrameStream(info, pts, todo[0], todo[-1], size=(w, h), pix="rgb24"):
                ctx.check()
                if f in need:
                    buf.append((f, img))
                if len(buf) == bs:
                    push()
                    if len(ready) > 3:
                        infer()
            if buf:
                push()
            while ready:
                ctx.check()
                infer()
            for job in saving:
                job.result()
    meta = read_json(folder / "depth.json", {}) or {}
    meta.update({"model": model_id, "license": MODELS[model_id].license, "preset": preset, "width": w, "height": h, "first": first,
                 "last": last, "kind": "relative inverse depth", "device": device or meta.get("device")})
    write_json(folder / "depth.json", meta)
    if fits:
        f = np.array(sorted(fits))
        np.savez(folder / "fits.npz", frames=f, values=np.array([fits[int(k)] for k in f]), solve=solve.meta["id"])
    return meta


def align_depth(folder: Path, solve: Solve, info: dict, ctx: JobContext | None = None) -> dict:
    """Fit the predictions to the solve and store the per-frame scale and offset."""
    ctx = ctx or JobContext()
    folder = Path(folder)
    meta = read_json(folder / "depth.json")
    frames, known = np.arange(meta["first"], meta["last"] + 1), None
    if (folder / "fits.npz").exists():
        with np.load(folder / "fits.npz") as z:
            if str(z["solve"]) == solve.meta["id"]:
                known = {int(f): tuple(v) for f, v in zip(z["frames"], z["values"].tolist())}

    def load(f: int):
        ctx.check()
        ctx.progress((f - meta["first"] + 1) / len(frames), f"Frame {f}")
        p = folder / "pred" / f"{f:06d}.npy"
        return np.load(p) if p.exists() else None

    with ctx.stage("Aligning depth to the scene"):
        r = fit_clip(solve, frames, load, info["width"], info["height"], smooth=max(2.0, info["fps"] / 8), known=known)
    tmp = folder / "align.tmp.npz"
    np.savez(tmp, **r)
    tmp.replace(folder / "align.npz")
    e = r["error"][np.isfinite(r["error"])]
    meta.update({"solve": solve.meta["id"], "aligned": bool(r["aligned"]),
                 "relative_error": float(np.median(e)) if len(e) else None, "aligned_frames": int(len(e))})
    write_json(folder / "depth.json", meta)
    return meta
