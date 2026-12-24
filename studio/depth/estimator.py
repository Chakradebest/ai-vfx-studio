"""Local monocular depth over a frame range, batched, resumable, bounded by free GPU memory."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from studio.depth.align import fit_clip
from studio.gpu.models import MODELS, require
from studio.gpu.monitor import batch_for
from studio.jobs.context import JobContext
from studio.media.stream import FrameStream
from studio.storage.files import read_json, write_json
from studio.tracking.solver import Solve

SHORT_SIDE = {"preview": 294, "balanced": 518, "high": 770}


def model_size(width: int, height: int, short: int) -> tuple[int, int]:
    s = short / min(width, height)
    return max(14, round(width * s / 14) * 14), max(14, round(height * s / 14) * 14)


def run_depth(info: dict, pts, first: int, last: int, folder: Path, model_id: str = "depth-anything-v2-small",
              preset: str = "balanced", ctx: JobContext | None = None, device: str = "auto", batch: int | None = None) -> dict:
    """Write pred/<frame>.npy (float16 relative inverse depth). Existing frames are kept, so a stopped run resumes."""
    ctx = ctx or JobContext()
    path = require(model_id)
    import torch
    from transformers import AutoModelForDepthEstimation
    folder = Path(folder)
    (folder / "pred").mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if device != "cpu" and torch.cuda.is_available() else "cpu")
    w, h = model_size(info["width"], info["height"], SHORT_SIDE[preset])
    todo = [f for f in range(first, last + 1) if not (folder / "pred" / f"{f:06d}.npy").exists()]
    peak = 0
    if todo:
        with ctx.stage("Loading depth model"):
            net = AutoModelForDepthEstimation.from_pretrained(str(path), local_files_only=True).to(dev).eval()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        bs = batch or (batch_for(260 * w * h / (518 * 924), maximum=12) if dev.type == "cuda" else 1)
        mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=dev)[None, :, None, None]
        need, n = set(todo), last - first + 1 - len(todo)
        total = last - first + 1

        def infer(items) -> None:
            nonlocal bs, n
            k = 0
            while k < len(items):
                part = items[k:k + bs]
                try:
                    x = torch.from_numpy(np.stack([p[1] for p in part])).to(dev).permute(0, 3, 1, 2).float() / 255
                    with torch.inference_mode(), torch.autocast(dev.type, torch.float16, enabled=dev.type == "cuda"):
                        d = net(pixel_values=(x - mean) / std).predicted_depth
                    d = d.float().cpu().numpy().astype(np.float16)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if bs == 1:
                        raise
                    bs = max(1, bs // 2)
                    ctx.log(f"GPU memory is short; batch size reduced to {bs}")
                    continue
                for (f, _), v in zip(part, d):
                    tmp = folder / "pred" / f"{f:06d}.tmp.npy"
                    np.save(tmp, v)
                    tmp.replace(folder / "pred" / f"{f:06d}.npy")
                    n += 1
                k += len(part)
                ctx.progress(n / total, f"Frame {part[-1][0]}", frame=part[-1][0])

        with ctx.stage("Estimating depth"):
            buf = []
            for f, img in FrameStream(info, pts, todo[0], todo[-1], size=(w, h), pix="rgb24"):
                ctx.check()
                if f in need:
                    buf.append((f, img))
                if len(buf) >= bs:
                    infer(buf)
                    buf = []
            if buf:
                infer(buf)
        if dev.type == "cuda":
            peak = torch.cuda.max_memory_allocated() // 2**20
        del net
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    meta = read_json(folder / "depth.json", {}) or {}
    meta.update({"model": model_id, "license": MODELS[model_id].license, "preset": preset, "width": w, "height": h, "first": first,
                 "last": last, "kind": "relative inverse depth", "device": dev.type, "peak_vram_mb": peak or meta.get("peak_vram_mb")})
    write_json(folder / "depth.json", meta)
    return meta


def align_depth(folder: Path, solve: Solve, info: dict, ctx: JobContext | None = None) -> dict:
    """Fit the predictions to the solve and store the per-frame scale and offset."""
    ctx = ctx or JobContext()
    folder = Path(folder)
    meta = read_json(folder / "depth.json")
    frames = np.arange(meta["first"], meta["last"] + 1)

    def load(f: int):
        ctx.check()
        ctx.progress((f - meta["first"] + 1) / len(frames), f"Frame {f}")
        p = folder / "pred" / f"{f:06d}.npy"
        return np.load(p) if p.exists() else None

    with ctx.stage("Aligning depth to the scene"):
        r = fit_clip(solve, frames, load, info["width"], info["height"], smooth=max(2.0, info["fps"] / 8))
    tmp = folder / "align.tmp.npz"
    np.savez(tmp, **r)
    tmp.replace(folder / "align.npz")
    e = r["error"][np.isfinite(r["error"])]
    meta.update({"solve": solve.meta["id"], "aligned": bool(r["aligned"]),
                 "relative_error": float(np.median(e)) if len(e) else None, "aligned_frames": int(len(e))})
    write_json(folder / "depth.json", meta)
    return meta
