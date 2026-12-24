"""Carry approved key masks through the clip, with resume and interpolation for high frame rates."""

from __future__ import annotations

import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from studio.compositing.matte import MaskFiles, mask_size
from studio.core.errors import StudioError
from studio.gpu.models import MODELS, ai_runtime, is_installed
from studio.jobs.context import JobContext
from studio.media.stream import FrameStream, fit_size
from studio.storage.files import write_json
from studio.storage.project import Project


def make_engine(engine: str = "auto"):
    """``auto`` picks an installed SAM model, otherwise the classic engine."""
    from studio.segmentation.classic import ClassicEngine
    if engine == "classic":
        return ClassicEngine()
    if engine == "auto":
        if ai_runtime()["torch"]:
            for m in ("sam2.1-small", "sam2.1-base-plus", "sam2.1-tiny"):
                if is_installed(m):
                    engine = m
                    break
        if engine == "auto":
            return ClassicEngine()
    if engine not in MODELS:
        raise StudioError("engine_unknown", "This mask engine is not known.")
    from studio.segmentation.sam import SamEngine
    return SamEngine(engine)


def reversed_frames(info: dict, pts, hi: int, lo: int, step: int, size, block: int = 48) -> Iterator[tuple[int, np.ndarray]]:
    """Frames from hi down to lo. Videos only decode forward, so this reads one block at a time."""
    last = hi
    while last >= lo:
        first = max(lo + (last - lo) % step, last - (block - 1) * step)
        yield from reversed(list(FrameStream(info, pts, first, last, step, size, "rgb24")))
        last = first - step


def _signed_distance(m: np.ndarray) -> np.ndarray:
    m = (m > 127).astype(np.uint8)
    return cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)


def between(a: np.ndarray, b: np.ndarray, count: int) -> list[np.ndarray]:
    """``count`` evenly spaced masks between two outlines. Blending signed distance fields moves the edge instead of
    cross-fading it. The fields are smooth, so half resolution loses nothing visible and is four times faster."""
    if not (a > 127).any() or not (b > 127).any():
        return [a if (i + 1) / (count + 1) < 0.5 else b for i in range(count)]
    h, w = a.shape
    size = (w // 2, h // 2) if w > 640 else (w, h)
    sa, sb = (_signed_distance(cv2.resize(m, size, interpolation=cv2.INTER_AREA) if size != (w, h) else m) for m in (a, b))
    out = []
    for i in range(count):
        t = (i + 1) / (count + 1)
        d = (1 - t) * sa + t * sb
        if size != (w, h):
            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR)
        out.append((d > 0).astype(np.uint8) * 255)
    return out


def auto_step(fps: float) -> int:
    return max(1, round(fps / 60)) if fps > 80 else 1


def propagate(project: Project, layer_id: str, info: dict, pts, first: int, last: int, engine: str = "auto",
              step: int | None = None, ctx: JobContext | None = None) -> dict:
    """Propagate in both directions from the approved frames of a layer. A cancelled run continues where it stopped."""
    ctx = ctx or JobContext()
    files = MaskFiles(project, layer_id)
    keys = [k for k in files.keys() if first <= k <= last]
    if not keys:
        raise StudioError("no_key_mask", "This layer has no approved mask in the range.",
                          "Click the object or paint it on one frame first.")
    step = step or auto_step(info["fps"])
    with ctx.stage("Loading mask engine"):
        eng = make_engine(engine)
        eng.stride = step
    mw, mh = mask_size(info)
    sw, sh = fit_size(info["width"], info["height"], 1280 if eng.id != "classic" else 960)

    # Resume only when nothing that shapes the result has changed.
    sig = {"keys": [(k, files.key_path(k).stat().st_mtime_ns) for k in keys], "engine": eng.id, "step": step, "range": [first, last],
           "source": info["fingerprint"]["value"]}
    state = files.dir / "propagation.json"
    done: set[int] = set()
    try:
        prev = json.loads(state.read_text())
        if prev["signature"] == json.loads(json.dumps(sig)) and not prev["complete"]:
            done = {f for f in prev["done"] if files.raw_path(f).exists()}
    except (OSError, ValueError, KeyError):
        pass
    if not done:
        for f in (files.dir / "raw").glob("[0-9]*.png"):  # results of the previous propagation of this layer
            if first <= int(f.stem) <= last:
                f.unlink()

    def save(complete: bool) -> None:
        write_json(state, {"signature": sig, "done": sorted(done), "complete": complete})

    with ctx.stage("Reading approved frames"):
        key_rgb = {}
        for k in keys:
            _, rgb = next(iter(FrameStream(info, pts, k, k, 1, (sw, sh), "rgb24")))
            key_rgb[k] = (rgb, files.read(k))
        eng.start(key_rgb)

    total = max(1, (last - keys[0]) // step + (keys[0] - first) // step)
    count = [0]

    def run(frames, reverse: bool) -> None:
        anchor = keys[0]
        eng.seed(*key_rgb[anchor])
        warm: list[tuple[int, np.ndarray]] = []
        for f, rgb in frames:
            if ctx.cancelled:
                save(False)
                ctx.check()
            count[0] += 1
            if f in key_rgb:
                eng.seed(*key_rgb[f])
                continue
            if f in done:
                # Finished earlier. Keep the last few to rebuild the short-term memory before continuing.
                warm.append((f, rgb))
                warm[:] = warm[-7:]
                continue
            for wf, wr in warm:
                eng.seed(wr, files.read(wf))
                eng.step(wf, wr, reverse)
            warm.clear()
            m = eng.step(f, rgb, reverse)
            files.write(f, cv2.resize(m, (mw, mh), interpolation=cv2.INTER_LINEAR) if m.shape != (mh, mw) else m)
            done.add(f)
            if count[0] % 25 == 0:
                save(False)
            ctx.progress(min(1.0, count[0] / total), f"Frame {f}", frame=f)

    with ctx.stage("Propagating mask"):
        run(FrameStream(info, pts, keys[0], last, step, (sw, sh), "rgb24"), False)
        if keys[0] > first:
            run(reversed_frames(info, pts, keys[0], first, step, (sw, sh)), True)
        save(False)
    if step > 1:
        with ctx.stage("Filling in-between frames"):
            have = [f for f in files.frames() if first <= f <= last]

            def fill(pair) -> int:
                a, b = pair
                if b - a > 1:
                    for k, m in enumerate(between(files.read(a), files.read(b), b - a - 1), a + 1):
                        files.write(k, m)
                return b

            pairs = list(zip(have[:-1], have[1:]))
            with ThreadPoolExecutor(8) as ex:
                for k in range(0, len(pairs), 32):  # small groups keep cancellation quick
                    ctx.check()
                    b = list(ex.map(fill, pairs[k:k + 32]))[-1]
                    ctx.progress(min(1.0, (k + 32) / len(pairs)), f"Frame {b}")
            for edge, rng in ((have[0], range(first, have[0])), (have[-1], range(have[-1] + 1, last + 1))):
                for f in rng:
                    files.write(f, files.read(edge))
    save(True)
    layer = project.layer(layer_id)
    layer.engine = eng.id
    layer.keyframes = files.keys()
    project.put_layer(layer)
    return {"frames": len(files.frames()), "engine": eng.id, "step": step}
