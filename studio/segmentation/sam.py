"""Click selection, suggestions and video propagation with SAM 2.1 or the much lighter EdgeTAM, which share their design.

The models are split into graphs, see scripts/export_models.py: ``encode`` looks at a picture once, whatever the number of objects.
``step`` finds one object in it, guided by the memory of earlier frames. Memories stay on the graphics card.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from studio.ai.models import MODELS, require
from studio.ai.runtime import Graph, trusted
from studio.compositing.matte import clean, guided_filter

SIDE = 1024
SLOTS, POINTERS = 7, 16
FEATURES = ("high0", "high1", "low")
MEMORY = ("memory", "place", "pointer")


@dataclass
class Track:
    """What the model remembers of one object."""

    keys: dict[int, dict] = field(default_factory=dict)  # approved frames, never forgotten
    recent: deque = field(default_factory=lambda: deque(maxlen=POINTERS - 1))

    def feeds(self, frame: int, reverse: bool) -> dict:
        near = sorted(self.keys, key=lambda k: abs(k - frame))[:4]
        slots = [(0, self.keys[k]) for k in near]
        slots += [(i + 1, m) for i, m in enumerate(list(self.recent)[::-1][:SLOTS - len(slots)])]
        past = [k for k in near if (k >= frame if reverse else k <= frame)]
        pointers = [(min(POINTERS - 1, abs(frame - k)), self.keys[k]) for k in past]
        pointers += [(i + 1, m) for i, m in enumerate(list(self.recent)[::-1][:POINTERS - len(pointers)])]
        out = {"age": np.array([a for a, _ in slots] + [0] * (SLOTS - len(slots)), np.int64),
               "age_on": np.float32([1] * len(slots) + [0] * (SLOTS - len(slots))),
               "pointer_age": np.float32([a for a, _ in pointers] + [0] * (POINTERS - len(pointers))),
               "pointer_on": np.float32([1] * len(pointers) + [0] * (POINTERS - len(pointers)))}
        fill = slots[0][1]
        for i in range(SLOTS):
            m = slots[i][1] if i < len(slots) else fill
            out[f"m{i}"], out[f"p{i}"] = m["memory"], m["place"]
        for i in range(POINTERS):
            out[f"o{i}"] = (pointers[i][1] if i < len(pointers) else fill)["pointer"]
        return out


class SamEngine:
    side = SIDE

    def __init__(self, model_id: str = "edgetam"):
        self.id, self.title = model_id, MODELS[model_id].title
        self.path = require(model_id)
        self._graphs: dict[str, Graph] = {}
        self._embed_key = None

    def _graph(self, name: str) -> Graph:
        if name not in self._graphs:
            if "encode" not in self._graphs:
                x = np.random.default_rng(0).integers(0, 255, (1, SIDE, SIDE, 3), np.uint8)
                self._graphs["encode"] = trusted(f"{self.id}/encode", self.path / "encode.onnx", None, {"picture": x})
            if name != "encode":  # all parts run on the same device, because they hand over their results
                self._graphs[name] = Graph(self.path / f"{name}.onnx", gpu=self._graphs["encode"].gpu is not None)
        return self._graphs[name]

    @property
    def device(self) -> str:
        return "gpu" if self._graph("encode").gpu else "cpu"

    def look(self, rgb: np.ndarray) -> dict:
        """Features of a picture of any size."""
        if rgb.shape[:2] != (SIDE, SIDE):
            rgb = cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        return self._graph("encode")(keep=FEATURES, picture=rgb[None])

    def _embed(self, rgb: np.ndarray) -> dict:
        key = hash(rgb[::16, ::16].tobytes())
        if key != self._embed_key:
            self._embeds, self._embed_key = self.look(rgb), key
        return self._embeds

    # --- selection ---------------------------------------------------------
    def predict(self, rgb: np.ndarray, points: list, box: list | None) -> np.ndarray:
        """points are [x, y, label] and box is [x0, y0, x1, y1], both in 0..1. Returns uint8 0/255 at input size."""
        xy = [[box[0], box[1]], [box[2], box[3]]] if box else []
        lab = [2, 3] if box else []
        xy, lab = xy + [[p[0], p[1]] for p in points], lab + [int(p[2]) for p in points]
        if not box:
            xy, lab = [*xy, [0, 0]], [*lab, -1]  # the model expects an empty point at the end
        r = self._graph("prompt")(**self._embed(rgb), points=np.float32([xy]) * SIDE, labels=np.int32([lab]))
        single = len(points) + (2 if box else 0) > 1
        j = 0 if single else 1 + int(r["scores"][0, 1:].argmax())
        return to_mask(r["masks"][0, j], rgb.shape[:2], cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA))

    def _spots(self, e: dict, points: np.ndarray) -> dict:
        """Masks and scores for one click each. A graphics card takes all at once, the processor four at a time, which needs far less memory."""
        g = self._graph("prompt")
        n = len(points) if g.gpu else 4
        r = [g(**e, points=points[i:i + n], labels=np.tile(np.int32([1, -1]), (len(points[i:i + n]), 1))) for i in range(0, len(points), n)]
        return {k: np.concatenate([x[k] for x in r]) for k in ("masks", "scores")}

    def grab(self, rgb: np.ndarray, box: list) -> np.ndarray:
        """The object inside a roughly drawn box. A box alone makes the model return whatever fills it best, often the ground around."""
        lo, size = np.array(box[:2]), np.array(box[2:]) - np.array(box[:2])
        at = np.stack(np.meshgrid(np.linspace(0.2, 0.8, 7), np.linspace(0.2, 0.8, 4)), -1).reshape(-1, 2)
        part = np.stack([(lo + at * size) * SIDE, np.zeros_like(at)], 1).astype(np.float32)
        r = self._spots(self._embed(rgb), part)
        m, s = r["masks"][:, 1:].reshape(-1, 256, 256), r["scores"][:, 1:].ravel()
        inside = np.zeros((256, 256), bool)
        x0, y0, x1, y1 = (np.array(box) * 256).round().astype(int)
        inside[max(0, y0 - 1):y1 + 1, max(0, x0 - 1):x1 + 1] = True
        on = m > 0
        area = on.sum((1, 2))
        within = (on & inside).sum((1, 2)) / np.maximum(area, 1)
        score = s * (within > 0.93) * np.sqrt(area / max(1, inside.sum()))
        k = int(score.argmax())
        if score[k] <= 0:
            return self.predict(rgb, [[*(lo + size / 2), 1]], box)
        ys, xs = np.nonzero(on[k])
        tight = [xs.min() / 256, ys.min() / 256, (xs.max() + 1) / 256, (ys.max() + 1) / 256]
        q = at[k // (len(s) // 28)]
        out = self.predict(rgb, [[*(lo + q * size), 1]], tight)
        found = cv2.resize(out, (256, 256), interpolation=cv2.INTER_AREA) > 127
        if (found & on[k]).sum() > 0.7 * (found | on[k]).sum():
            return out
        return to_mask(m[k], rgb.shape[:2], cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA))

    def everything(self, rgb: np.ndarray, grid: tuple[int, int] = (14, 14), least: float = 0.003, most: float = 0.75, alike: float = 0.65) -> list[dict]:
        """Confident, stable and distinct regions around a grid of points, as {"score", "mask"} with 256 x 256 logits."""
        e = self._embed(rgb)
        gx, gy = ((np.arange(n) + 0.5) / n * SIDE for n in grid)
        pts = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 1, 2).astype(np.float32)
        pts = np.concatenate([pts, np.zeros_like(pts)], 1)
        cand = []
        for k in range(0, len(pts), 28):
            part = pts[k:k + 28]
            n = len(part)
            part = np.concatenate([part, np.repeat(part[-1:], 28 - n, 0)])  # one fixed size, so the graphics card compiles once
            r = self._spots(e, part)
            m, s = r["masks"][:n, 1:].reshape(-1, 256, 256), r["scores"][:n, 1:].ravel()
            for i in np.flatnonzero(s > 0.75):
                on = m[i] > 0
                area = on.mean()
                if least < area < most and (m[i] > 1).sum() / max(1, (m[i] > -1).sum()) > 0.85:
                    cand.append((float(s[i]), m[i], on))
        cand.sort(key=lambda c: -c[0])
        kept: list[dict] = []
        for s, m, on in cand:
            if all((on & k["on"]).sum() / (on | k["on"]).sum() <= alike for k in kept):
                kept.append({"score": s, "mask": m, "on": on})
        return kept

    def suggest(self, rgb: np.ndarray, limit: int = 24) -> list[dict]:
        out, small = [], cv2.resize(rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        for c in self.everything(rgb)[:limit]:
            full = to_mask(c["mask"], rgb.shape[:2], small)
            ys, xs = np.nonzero(full)
            if len(xs):
                out.append({"score": round(c["score"], 3), "area": float((full > 0).mean()), "mask": full,
                            "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]})
        return sorted(out, key=lambda d: -d["area"])

    # --- video -------------------------------------------------------------
    def memory_of(self, features: dict, mask: np.ndarray) -> dict:
        m = (cv2.resize(mask, (SIDE, SIDE), interpolation=cv2.INTER_AREA) > 127).astype(np.float32)
        return self._graph("start")(keep=MEMORY, **features, mask=m[None, None])

    def find(self, t: Track, features: dict, frame: int, reverse: bool) -> np.ndarray:
        """Where the object is on the next frame, as 256 x 256 logits. The answer is remembered."""
        r = self._graph("step")(keep=MEMORY, **features, **t.feeds(frame, reverse))
        t.recent.append({k: r[k] for k in MEMORY})
        return r["mask"]


def to_mask(logits: np.ndarray, size: tuple[int, int], rgb: np.ndarray | None = None) -> np.ndarray:
    """A mask of (height, width) from the model's coarse answer. With the picture it was found in, the outline is pulled onto its edges."""
    h, w = size
    if rgb is None or not (logits > 0).any():
        up = cv2.resize(logits.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        return clean((up > 0).astype(np.uint8) * 255)
    n = logits.shape[0]
    s = rgb.shape[0] // n
    ys, xs = np.nonzero(logits > -4)  # only the surroundings of the object need work
    y0, y1, x0, x1 = max(0, ys.min() - 3), min(n, ys.max() + 4), max(0, xs.min() - 3), min(n, xs.max() + 4)
    cut = logits[y0:y1, x0:x1].astype(np.float32)
    up = cv2.resize(cut, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(rgb[y0 * s:y1 * s, x0 * s:x1 * s], cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    soft = np.clip(up / 8 + 0.5, 0, 1)
    fine = guided_filter(gray, soft, 4, 1e-3)
    sure = np.abs(up) > 6
    fine[sure] = soft[sure]
    out = np.zeros(rgb.shape[:2], np.float32)
    out[y0 * s:y1 * s, x0 * s:x1 * s] = fine
    return clean((cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR) > 0.5).astype(np.uint8) * 255)
