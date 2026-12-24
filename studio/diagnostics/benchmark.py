"""Measure the real pipeline on this computer with generated 4K 240 fps footage of known geometry."""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

import numpy as np
import psutil

from studio.core.transforms import umeyama
from studio.diagnostics.report import environment
from studio.diagnostics.synthetic import make_scene, write_video
from studio.gpu.models import ai_runtime, is_installed
from studio.gpu.monitor import usage
from studio.jobs.context import JobContext
from studio.media.ffmpeg import has_encoder, run, tool
from studio.media.stream import FrameStream
from studio.storage.files import app_home, write_json


class _Peak(threading.Thread):
    """Samples memory of this process and of the GPU while the benchmark runs."""

    def __init__(self):
        super().__init__(daemon=True)
        self.ram = self.vram = self.gpu = 0.0
        self.stop = threading.Event()

    def run(self) -> None:
        me = psutil.Process()
        while not self.stop.wait(0.2):
            self.ram = max(self.ram, me.memory_info().rss / 2**30)
            u = usage()
            self.vram, self.gpu = max(self.vram, u["vram_used_gb"] or 0), max(self.gpu, u["gpu"] or 0)


def make_clip(folder: Path, frames: int = 480) -> Path:
    """4K HEVC at 240 fps: a quarter-resolution render, enlarged with grain. Decode load is that of real 4K."""
    out = folder / f"bench_4k240_{frames}.mp4"
    if out.exists():
        return out
    folder.mkdir(parents=True, exist_ok=True)
    small = folder / "render.mp4"
    write_video(make_scene("walk", frames, 960, 540, 820.0, fps=240, noise=0), small, crf=8, workers=12)
    enc = ["-c:v", "hevc_nvenc", "-preset", "p4", "-b:v", "120M"] if has_encoder("hevc_nvenc") else ["-c:v", "libx265", "-preset", "ultrafast", "-crf", "20"]
    tmp = folder / "tmp.mp4"
    r = run([tool("ffmpeg"), "-y", "-v", "error", "-i", str(small), "-vf", "scale=3840:2160:flags=lanczos,noise=alls=6:allf=t", *enc,
             "-tag:v", "hvc1", "-pix_fmt", "yuv420p", str(tmp)], timeout=600)
    if r.returncode:
        raise RuntimeError(r.stderr.decode(errors="replace")[-400:])
    tmp.replace(out)
    small.unlink()
    return out


def run_benchmark(ctx: JobContext | None = None, quick: bool = True, report: Path | None = None) -> dict:
    from studio.jobs.services import (
        apply_result,
        depth,
        export,
        import_media,
        mask_propagate,
        solve,
        track_folder,
    )
    from studio.storage.project import Project
    from studio.tracking.klt import CpuTracker, make_tracker
    from studio.tracking.solver import Solve
    ctx = ctx or JobContext()
    n = 480 if quick else 1440
    root = app_home() / "benchmark"
    rows: list[dict] = []

    def add(name: str, value: float, unit: str, **extra) -> None:
        rows.append({"name": name, "value": round(value, 2), "unit": unit, **extra})

    peak = _Peak()
    peak.start()
    try:
        with ctx.stage("Preparing 4K 240 fps footage"):
            clip = make_clip(root, n)
        shutil.rmtree(root / "run.vfxproj", ignore_errors=True)  # this benchmark's own earlier run
        p = Project.create(root, "run")
        apply_result(p, import_media(p, {"path": str(clip)}, ctx))
        info, pts = dict(p.media), np.load(p.path("media", "index.npz"))["pts"]
        with ctx.stage("Decoding"):
            for hw, name, count in (("auto", "hardware", n), ("off", "CPU", min(n, 240))):
                s = FrameStream(info, pts, 0, count - 1, 1, (1280, 720), "gray", hw)
                t = time.perf_counter()
                k = sum(1 for _ in s)
                add(f"Decode 4K HEVC, {name}", k / (time.perf_counter() - t), "frames/s", decoder=s.decoder)
        with ctx.stage("Features and flow"):
            imgs = [g for _, g in FrameStream(info, pts, 0, 236, 4, (1280, 720), "gray")]
            for tr in (CpuTracker(), make_tracker("auto")):
                det, flow = [], []
                tr.set_frame(imgs[0])
                pt = tr.detect(None, 800, np.zeros((0, 2)), 18)
                for g in imgs[1:]:
                    ctx.check()
                    t0 = time.perf_counter()
                    tr.set_frame(g)
                    q, ok, _ = tr.track(pt)
                    t1 = time.perf_counter()
                    new = tr.detect(None, max(1, 800 - int(ok.sum())), q[ok], 18)
                    t2 = time.perf_counter()
                    flow.append(t1 - t0), det.append(t2 - t1)
                    pt = np.concatenate([q[ok], new])
                add(f"Feature detection, {tr.name}", 1e3 * float(np.median(det)), "ms/frame")
                add(f"Feature matching, {tr.name}", 1e3 * float(np.median(flow)), "ms/frame")
        c2 = JobContext(ctx._emit, ctx.cancel_event)
        t = time.perf_counter()
        r = solve(p, {"fresh": True}, c2)
        total = time.perf_counter() - t
        apply_result(p, r)
        tm = c2.timings
        add("Tracking", n / tm["Tracking features"], "source frames/s", step=r["tracks"]["meta"]["step"])
        add("Reconstruction", tm.get("Reconstructing the scene", 0), "s")
        add("Bundle adjustment", tm.get("Bundle adjustment", 0), "s")
        add("Solving every frame", tm.get("Solving every frame", 0) + tm.get("Solving fast sections", 0), "s")
        add("Track and solve in total", total, "s", frames=n)
        sv = Solve(p.solve_dir(r["solve"]["id"]))
        gt = make_scene("walk", n)
        gc = -np.einsum("nji,nj->ni", gt.r_wc, gt.t_wc)
        s_, r_, t_ = umeyama(sv.centers, gc)
        e = np.linalg.norm(s_ * sv.centers @ r_.T + t_ - gc, axis=1)
        add("Focal length error", 100 * abs(sv.focal[0] / (820 * 4) - 1), "%")
        add("Largest camera position error", 100 * float(e.max() / np.linalg.norm(np.diff(gc, axis=0), axis=1).sum()), "% of path")
        p.data["range"] = [0, 239]
        if ai_runtime()["torch"] and is_installed("depth-anything-v2-small"):
            shutil.rmtree(p.path("cache", "depth"), ignore_errors=True)
            c3 = JobContext(ctx._emit, ctx.cancel_event)
            d = depth(p, {}, c3)
            apply_result(p, d)
            add("Depth estimation", 240 / c3.timings["Estimating depth"], "frames/s", peak_vram_mb=d["depth"]["meta"]["peak_vram_mb"])
        import cv2

        from studio.compositing.matte import MaskFiles, mask_size
        from studio.diagnostics.synthetic import object_mask
        x = p.new_layer("Wall")
        p.save()
        MaskFiles(p, x.id).write(0, cv2.resize(object_mask(gt, 0, "wall"), mask_size(info), interpolation=cv2.INTER_NEAREST), key=True)
        c4 = JobContext(ctx._emit, ctx.cancel_event)
        m = mask_propagate(p, {"layer": x.id}, c4)
        apply_result(p, m)
        add(f"Mask propagation, {m['propagation']['engine']}", 240 / (c4.timings["Propagating mask"] + c4.timings.get("Filling in-between frames", 0)),
            "source frames/s", step=m["propagation"]["step"])
        t = time.perf_counter()
        export(p, {}, ctx)
        add("Export with masks and depth", 240 / (time.perf_counter() - t), "frames/s")
        fps = next(q["value"] for q in rows if q["name"] == "Tracking")
        add("Estimate for 10 min of 4K 240 fps, tracking only", 144000 / fps / 60, "min", estimate=True)
        del track_folder
    finally:
        peak.stop.set()
    add("Peak memory of the engine", peak.ram, "GB")
    if peak.vram:
        add("Peak video memory in use", peak.vram, "GB")
        add("Peak GPU load", peak.gpu, "%")
    out = {"created": time.strftime("%Y-%m-%d %H:%M"), "input": {"width": 3840, "height": 2160, "fps": 240, "frames": n, "codec": "hevc", "preset": "balanced"},
           "environment": environment(), "rows": rows}
    f = report or app_home() / "benchmark" / f"report_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out["file"] = str(f)
    write_json(f, out)
    return out
