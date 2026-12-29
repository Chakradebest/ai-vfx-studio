"""Carry approved key masks through the clip: several layers in one pass, with resume and interpolation for high frame rates."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from studio.ai.models import MODELS, best
from studio.ai.runtime import available, threads
from studio.compositing.matte import MaskFiles, mask_size
from studio.core.errors import StudioError
from studio.jobs.context import JobContext
from studio.media.stream import FrameStream, fit_size
from studio.storage.files import write_json
from studio.storage.project import Project


def make_engine(engine: str = "auto"):
    """``auto`` picks the best installed AI model, otherwise the classic engine."""
    from studio.segmentation.classic import ClassicEngine
    if engine == "auto":
        engine = (best("segmentation") if available() else None) or "classic"
    if engine == "classic":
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
    """Between two analysed frames an outline moves so little that it can be filled in. Up to 48 per second every frame is analysed."""
    return max(1, round(fps / 30)) if fps > 48 else 1


class _Classic:
    """Lets the classic engine follow several objects: it keeps one state per object and looks at whole pictures."""

    def __init__(self, engine):
        self.make, self.of = type(engine), {}

    def start(self, lid: str, keys: dict) -> None:
        self.of[lid] = e = self.make()
        e.start(keys)

    def seed(self, lid: str, frame: int, rgb, mask, key: bool) -> None:
        self.of[lid].seed(rgb, mask)

    def step(self, lids: list[str], frame: int, rgb, reverse: bool) -> dict:
        return {k: self.of[k].step(frame, rgb, reverse) for k in lids}

    def turn(self) -> None:
        pass


class _Sam:
    """Looks at each picture once and finds every object in it."""

    def __init__(self, engine):
        self.e, self.of = engine, {}

    def start(self, lid: str, keys: dict) -> None:
        from studio.segmentation.sam import Track
        self.of[lid] = Track({f: self.e.memory_of(self.e.look(rgb), m) for f, (rgb, m) in keys.items()})

    def seed(self, lid: str, frame: int, rgb, mask, key: bool) -> None:
        t = self.of[lid]
        t.recent.append(t.keys[frame] if key else self.e.memory_of(self.e.look(rgb), mask))

    def step(self, lids: list[str], frame: int, rgb, reverse: bool) -> dict:
        f = self.e.look(rgb)
        return {k: self.e.find(self.of[k], f, frame, reverse) for k in lids}

    def turn(self) -> None:
        for t in self.of.values():
            t.recent.clear()


def propagate(project: Project, layers: str | list[str], info: dict, pts, first: int, last: int, engine: str = "auto",
              step: int | None = None, ctx: JobContext | None = None, until_gone: int = 0) -> dict:
    """Propagate in both directions from the approved frames of one or more layers. A cancelled run continues where it stopped.

    until_gone ends each direction once nothing was found on so many frames in a row, for things that leave the picture.
    """
    ctx = ctx or JobContext()
    ids = [layers] if isinstance(layers, str) else list(layers)
    files = {k: MaskFiles(project, k) for k in ids}
    keys = {k: [f for f in files[k].keys() if first <= f <= last] for k in ids}
    ids = [k for k in ids if keys[k]]
    if not ids:
        raise StudioError("no_key_mask", "This layer has no approved mask in the range.", "Click the object or paint it on one frame first.")
    step = step or auto_step(info["fps"])
    with ctx.stage("Loading mask engine"):
        eng = make_engine(engine)
        classic = eng.id == "classic"
        run = _Classic(eng) if classic else _Sam(eng)
    size = mask_size(info)
    look = fit_size(info["width"], info["height"], 960) if classic else (eng.side, eng.side)

    # Resume only when nothing that shapes the result has changed.
    done: dict[str, set[int]] = {}
    sig = {}
    for k in ids:
        fk, state = files[k], files[k].dir / "propagation.json"
        sig[k] = {"keys": [(f, fk.key_path(f).stat().st_mtime_ns) for f in keys[k]], "engine": eng.id, "step": step, "range": [first, last],
                  "source": info["fingerprint"]["value"], "version": 2, **({"until_gone": until_gone} if until_gone else {})}
        done[k] = set()
        try:
            prev = json.loads(state.read_text())
            if prev["signature"] == json.loads(json.dumps(sig[k])) and not prev["complete"]:
                done[k] = {f for f in prev["done"] if fk.raw_path(f).exists()}
        except (OSError, ValueError, KeyError):
            pass
        if not done[k]:
            for f in (fk.dir / "raw").glob("[0-9]*.png"):  # results of the previous propagation of this layer
                if first <= int(f.stem) <= last:
                    f.unlink()

    pool = ThreadPoolExecutor(max(2, threads() // 2))
    waiting: deque = deque()

    def settle(limit: int = 0) -> None:
        while len(waiting) > limit:
            k, f, job = waiting.popleft()
            job.result()
            done[k].add(f)

    def save(complete: bool) -> None:
        settle()
        for k in ids:
            write_json(files[k].dir / "propagation.json", {"signature": sig[k], "done": sorted(done[k]), "complete": complete})

    def finish_one(k: str, f: int, m: np.ndarray, rgb: np.ndarray) -> None:
        if m.dtype != np.uint8:
            from studio.segmentation.sam import to_mask
            m = to_mask(m, (size[1], size[0]), rgb)
        elif m.shape != (size[1], size[0]):
            m = cv2.resize(m, size, interpolation=cv2.INTER_LINEAR)
        files[k].write(f, m)

    with ctx.stage("Reading approved frames"):
        key_rgb: dict[int, np.ndarray] = {}
        for f in sorted({f for k in ids for f in keys[k]}):
            ctx.check()
            key_rgb[f] = next(iter(FrameStream(info, pts, f, f, 1, look, "rgb24")))[1]
        for k in ids:
            run.start(k, {f: (key_rgb[f], files[k].read(f)) for f in keys[k]})

    begin = {k: keys[k][0] for k in ids}
    lo, hi = min(begin.values()), max(begin.values())
    total = max(1, (last - lo) // step + (hi - first) // step)
    count = 0

    def sweep(frames, reverse: bool) -> None:
        nonlocal count
        run.turn()
        warm: dict[str, deque] = {k: deque(maxlen=7) for k in ids}
        live: set[str] = set()
        empty = 0
        for f, rgb in frames:
            if ctx.cancelled:
                save(False)
                ctx.check()
            count += 1
            todo = []
            for k in ids:
                if (f > begin[k]) if reverse else (f < begin[k]):
                    continue
                if k not in live:
                    live.add(k)
                    if f not in keys[k]:  # with larger steps the approved frame itself may be skipped
                        run.seed(k, begin[k], key_rgb[begin[k]], files[k].read(begin[k]), True)
                if f in keys[k]:
                    warm[k].clear()
                    run.seed(k, f, rgb, files[k].read(f), True)
                elif f in done[k]:
                    warm[k].append((f, rgb))  # finished earlier; the last few rebuild the short-term memory
                else:
                    for g, r in warm[k]:
                        run.seed(k, g, r, files[k].read(g), False)
                    warm[k].clear()
                    todo.append(k)
            if todo:
                seen = False
                for k, m in run.step(todo, f, rgb, reverse).items():
                    seen |= bool((m > 0).any())
                    waiting.append((k, f, pool.submit(finish_one, k, f, m, rgb)))
                empty = 0 if seen else empty + 1
                settle(24)
            if count % 100 == 0:
                save(False)
            ctx.progress(min(1.0, count / total), f"Frame {f}", frame=f)
            if until_gone and empty >= until_gone:
                break

    try:
        with ctx.stage("Propagating mask"):
            sweep(FrameStream(info, pts, lo, last, step, look, "rgb24"), False)
            if hi > first:
                sweep(reversed_frames(info, pts, hi, first, step, look), True)
            save(False)
        if step > 1:
            with ctx.stage("Filling in-between frames"):
                for k in ids:
                    _fill(files[k], first, last, ctx, pool)
        save(True)
    finally:
        pool.shutdown(cancel_futures=True)
    for k in ids:
        x = project.layer(k)
        x.engine, x.keyframes = eng.id, files[k].keys()
        project.put_layer(x)
    return {"frames": len(files[ids[0]].frames()), "engine": eng.id, "step": step, "layers": ids, "device": "cpu" if classic else eng.device}


def _fill(files: MaskFiles, first: int, last: int, ctx: JobContext, pool: ThreadPoolExecutor) -> None:
    have = [f for f in files.frames() if first <= f <= last]

    def fill(pair) -> int:
        a, b = pair
        if b - a > 1:
            for k, m in enumerate(between(files.read(a), files.read(b), b - a - 1), a + 1):
                files.write(k, m)
        return b

    pairs = list(zip(have[:-1], have[1:]))
    for k in range(0, len(pairs), 32):  # small groups keep cancellation quick
        ctx.check()
        b = list(pool.map(fill, pairs[k:k + 32]))[-1]
        ctx.progress(min(1.0, (k + 32) / len(pairs)), f"Frame {b}")
    for edge, rng in ((have[0], range(first, have[0])), (have[-1], range(have[-1] + 1, last + 1))):
        for f in rng:
            files.write(f, files.read(edge))
