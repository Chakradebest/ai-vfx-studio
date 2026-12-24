"""Feature tracking over a whole clip: stream, detect, track, check, checkpoint."""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from studio.jobs.context import JobContext
from studio.media.stream import FrameStream, fit_size
from studio.storage.files import write_json
from studio.tracking.anchor import make_anchors
from studio.tracking.klt import make_tracker

ALGO = 4  # raise when results change, so old caches are not reused
CHUNK = 240  # tracked frames between checkpoints


@dataclass
class TrackSettings:
    long_side: int = 1280
    max_points: int = 800
    track_fps: float = 60.0
    window: int = 21
    levels: int = 4
    fb_limit: float = 0.8
    device: str = "auto"
    enhance: bool = False  # local contrast for low-texture footage
    anchor: bool = True  # compare points with their first appearance to remove drift

    def stride(self, fps: float) -> int:
        """Use every Nth frame so high frame rate footage is tracked near track_fps."""
        return max(1, int(round(fps / self.track_fps))) if fps > self.track_fps * 1.4 else 1


PRESETS = {
    "preview": TrackSettings(long_side=960, max_points=400, track_fps=30, window=17),
    "balanced": TrackSettings(),
    "high": TrackSettings(long_side=1920, max_points=1500, track_fps=120, window=25, fb_limit=0.6),
}


def settings_from(d: dict) -> TrackSettings:
    base = asdict(PRESETS.get(d.get("preset", "balanced"), PRESETS["balanced"]))
    base.update({k: v for k, v in d.items() if k in base and v is not None})
    return TrackSettings(**base)


MaskFn = Callable[[int, int, int], np.ndarray | None]
"""(frame, width, height) -> uint8 image, 255 where tracking is allowed, or None for everywhere."""


def _merge(folder: Path, n_chunks: int, sizes: list[int]) -> None:
    total = sum(sizes)
    from numpy.lib.format import open_memmap
    f = open_memmap(folder / "frame.npy", "w+", np.int32, (total,))
    t = open_memmap(folder / "track.npy", "w+", np.int32, (total,))
    x = open_memmap(folder / "xy.npy", "w+", np.float32, (total, 2))
    o = 0
    for c in range(n_chunks):
        with np.load(folder / f"chunk_{c:05d}.npz") as z:
            n = len(z["track"])
            f[o:o + n], t[o:o + n], x[o:o + n] = z["frame"], z["track"], z["xy"]
            o += n
    f.flush(), t.flush(), x.flush()
    del f, t, x


def run_tracking(info: dict, pts: np.ndarray, first: int, last: int, s: TrackSettings, folder: Path,
                 ctx: JobContext | None = None, mask_fn: MaskFn | None = None, hw: str = "auto") -> dict:
    """Track the range and write a TrackStore into folder. Continues from the last checkpoint if there is one."""
    ctx = ctx or JobContext()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    w, h = fit_size(info["width"], info["height"], s.long_side)
    scale = np.array([info["width"] / w, info["height"] / h], np.float32)
    step = s.stride(info["fps"])
    total = (last - first) // step + 1
    tracker = make_tracker(s.device, window=s.window, levels=s.levels, fb_limit=s.fb_limit)
    min_dist = max(6.0, 0.55 * np.sqrt(w * h / s.max_points))
    clahe = cv2.createCLAHE(3.0, (8, 8)) if s.enhance else None

    anchors = make_anchors(tracker.name) if s.anchor else None
    every = 2 if info["fps"] / step >= 48 else 1  # little can drift between frames this close together
    ids = np.zeros(0, np.int32)
    p = np.zeros((0, 2), np.float32)
    next_id, chunk, done = 0, 0, 0
    stats: list[tuple] = []  # frame, sharpness, flow, survival, count
    cuts: list[int] = []
    sizes: list[int] = []
    hist_prev = None
    state = folder / "state.npz"
    if state.exists():
        with np.load(state) as z:
            ids, p, next_id, chunk, done = z["ids"], z["p"], int(z["next_id"]), int(z["chunk"]), int(z["done"])
            stats, cuts, sizes = [tuple(r) for r in z["stats"]], z["cuts"].tolist(), z["sizes"].tolist()
            if anchors:
                anchors.load(z)
        ctx.log(f"Continuing at tracked frame {done} of {total}")
    resumed_at = done

    start = first + max(0, done - 1) * step  # re-read the last finished frame to restore the image state
    stream = FrameStream(info, pts, start, last, step, (w, h), "gray", hw)
    t_track = t_detect = t_prep = 0.0
    buf_f, buf_t, buf_x = [], [], []
    n_done = done

    def checkpoint() -> None:
        nonlocal chunk, buf_f, buf_t, buf_x
        if buf_t:
            tmp = folder / "chunk.tmp.npz"
            np.savez(tmp, frame=np.concatenate(buf_f), track=np.concatenate(buf_t), xy=np.concatenate(buf_x))
            sizes.append(sum(len(b) for b in buf_t))
            tmp.replace(folder / f"chunk_{chunk:05d}.npz")
            chunk += 1
            buf_f, buf_t, buf_x = [], [], []
        tmp = folder / "state.tmp.npz"
        np.savez(tmp, ids=ids, p=p, next_id=next_id, chunk=chunk, done=n_done,
                 stats=np.array(stats, float).reshape(-1, 5), cuts=np.array(cuts, int), sizes=np.array(sizes, int),
                 **(anchors.state() if anchors else {}))
        tmp.replace(state)

    with ctx.stage("Tracking features"):
        try:
            for frame, gray in stream:
                if ctx.cancelled:
                    checkpoint()
                    ctx.check()
                t0 = time.perf_counter()
                small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
                hist = cv2.calcHist([small], [0], None, [32], [0, 256]).ravel() / small.size
                sharp = float(cv2.Laplacian(gray[::2, ::2], cv2.CV_16S, ksize=1).std())
                if clahe:
                    gray = clahe.apply(gray)
                tracker.set_frame(gray)
                t1 = time.perf_counter()
                t_prep += t1 - t0
                if done and frame == start and resumed_at:
                    hist_prev = hist
                    continue
                flow, survival = 0.0, 1.0
                if n_done and len(p):
                    q, ok, _ = tracker.track(p)
                    ok = ok & _consistent(p, q, ok, w)
                    survival = float(ok.mean())
                    flow = float(np.median(np.linalg.norm(q[ok] - p[ok], axis=1))) if ok.any() else 0.0
                    changed = 0.5 * float(np.abs(hist - hist_prev).sum()) if hist_prev is not None else 0
                    if survival < 0.15 and (changed > 0.25 or survival < 0.04):
                        cuts.append(frame)
                        ok[:] = False
                        flow, survival = 0.0, 1.0
                    p, ids = q[ok], ids[ok]
                    if anchors:
                        anchors.keep(ok)
                        if n_done % every == 0:
                            p, fresh = anchors.correct(gray, p)
                            ids[fresh] = np.arange(next_id, next_id + fresh.sum(), dtype=np.int32)
                            next_id += int(fresh.sum())
                hist_prev = hist
                t2 = time.perf_counter()
                t_track += t2 - t1
                mask = mask_fn(frame, w, h) if mask_fn else None
                if mask is not None and len(p):
                    keep = mask[np.clip(np.round(p[:, 1]).astype(int), 0, h - 1),
                                np.clip(np.round(p[:, 0]).astype(int), 0, w - 1)] > 0
                    p, ids = p[keep], ids[keep]
                    if anchors:
                        anchors.keep(keep)
                if len(p) < 0.8 * s.max_points and (n_done % 3 == 0 or len(p) < 0.6 * s.max_points):
                    new = tracker.detect(mask, s.max_points - len(p), p, min_dist)
                    p = np.concatenate([p, new])
                    if anchors:
                        anchors.add(gray, new)
                    ids = np.concatenate([ids, np.arange(next_id, next_id + len(new), dtype=np.int32)])
                    next_id += len(new)
                t_detect += time.perf_counter() - t2
                buf_f.append(np.full(len(p), frame, np.int32))
                order = np.argsort(ids)
                buf_t.append(ids[order])
                buf_x.append((p[order] + 0.5) * scale)
                stats.append((frame, sharp, flow * float(scale[0]), survival, len(p)))
                n_done += 1
                if n_done % CHUNK == 0:
                    checkpoint()
                ctx.progress(n_done / total, f"Frame {frame} · {len(p)} points", frame=frame)
        finally:
            stream.close()
        checkpoint()

    st = np.array(stats, float).reshape(-1, 5)
    _merge(folder, chunk, sizes)
    np.savez(folder / "index.npz", frames=st[:, 0].astype(int), first=np.concatenate([[0], np.cumsum(st[:, 4])]).astype(np.int64),
             sharpness=st[:, 1], flow=st[:, 2], survival=st[:, 3], cuts=np.array(cuts, int))
    if stream.fallback_reason:
        ctx.warn("hw_decode_fallback", "Hardware decoding is not available for this footage, so the CPU decoded it.")
    meta = {"tracks": next_id, "observations": int(sum(sizes)), "frames": len(st), "step": step, "width": w, "height": h,
            "tracker": tracker.name, "decoder": stream.decoder, "settings": asdict(s), "cuts": cuts,
            "seconds": {"decode_wait": round(stream.wait_seconds, 3), "prepare": round(t_prep, 3),
                        "track": round(t_track, 3), "detect": round(t_detect, 3),
                        "wall": ctx.timings.get("Tracking features", 0)}, "resumed_at": resumed_at}
    write_json(folder / "meta.json", meta)
    for f in folder.glob("chunk_*.npz"):
        f.unlink()
    state.unlink(missing_ok=True)
    return meta


def _consistent(p: np.ndarray, q: np.ndarray, ok: np.ndarray, w: int) -> np.ndarray:
    """Reject points that jump far from what their neighbors do. Moving objects survive this on purpose:
    separating them needs geometry, which the solver has and a flow filter does not."""
    if ok.sum() < 12:
        return np.ones(len(p), bool)
    d = q - p
    med = np.median(d[ok], 0)
    dev = np.linalg.norm(d - med, axis=1)
    mad = np.median(dev[ok]) + 0.5
    return dev < max(12 * mad, 0.03 * w)


def track_from(info: dict, pts: np.ndarray, frame: int, xy: tuple[float, float], first: int, last: int,
               s: TrackSettings, ctx: JobContext | None = None, max_frames: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    """Follow one user-placed point forward and backward. Returns frames and full-resolution positions."""
    ctx = ctx or JobContext()
    w, h = fit_size(info["width"], info["height"], max(s.long_side, 1600))
    scale = np.array([info["width"] / w, info["height"] / h], np.float32)
    step = s.stride(info["fps"])
    base = first + round((frame - first) / step) * step
    out: dict[int, np.ndarray] = {}

    def follow(frames) -> None:
        tr = make_tracker("cpu", window=31, levels=s.levels, fb_limit=1.5)
        p = np.array([xy], np.float32) / scale - 0.5
        for f, g in frames:
            ctx.check()
            tr.set_frame(g)
            if tr.prev is not None:
                q, ok, _ = tr.track(p)
                if not ok[0]:
                    return
                p = q
            out[f] = ((p[0] + 0.5) * scale).astype(np.float32)
            ctx.progress(None, f"Frame {f}")

    with ctx.stage("Tracking your point"):
        end = min(last, base + max_frames * step)
        st = FrameStream(info, pts, base, end, step, (w, h), "gray")
        follow(st)
        # Backward: decode in blocks, then walk each block in reverse.
        tr_frames = []
        lo = max(first, base - 120 * step)
        for f, g in FrameStream(info, pts, lo, base, step, (w, h), "gray"):
            tr_frames.append((f, g))
        follow(reversed(tr_frames))
    fr = np.array(sorted(out))
    return fr, np.array([out[f] for f in fr])


def discard(folder: Path) -> None:
    shutil.rmtree(folder, ignore_errors=True)
