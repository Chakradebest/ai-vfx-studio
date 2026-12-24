"""Non-destructive mask finishing and mask files on disk.

masks/<layer>/raw/000123.png   what the propagation produced
masks/<layer>/key/000123.png   what the user approved or painted; always wins over raw
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from studio.media.images import read_gray, write_png
from studio.media.stream import fit_size
from studio.storage.project import MaskLayer, Project

MASK_LONG_SIDE = 1920


def mask_size(info: dict) -> tuple[int, int]:
    return fit_size(info["width"], info["height"], MASK_LONG_SIDE)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float) -> np.ndarray:
    """Edge-aware smoothing (He et al.) with a gray guide in 0..1. Pulls a mask edge onto the image edge."""
    k = (2 * radius + 1, 2 * radius + 1)
    box = lambda x: cv2.blur(x, k)  # noqa: E731
    mi, mp = box(guide), box(src)
    a = (box(guide * src) - mi * mp) / (box(guide * guide) - mi * mi + eps)
    b = mp - a * mi
    return box(a) * guide + box(b)


def finish(mask: np.ndarray, layer: MaskLayer, rgb: np.ndarray | None = None, scale: float = 1.0) -> np.ndarray:
    """Apply expand, edge refinement, feather and invert. Values are in source pixels; scale converts them."""
    m = mask
    n = int(round(abs(layer.expand) * scale))
    if n:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1))
        m = cv2.dilate(m, k) if layer.expand > 0 else cv2.erode(m, k)
    if layer.refine_edges and rgb is not None:
        if rgb.shape[:2] != m.shape:
            rgb = cv2.resize(rgb, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
        r = max(3, int(round(8 * scale)))
        a = guided_filter(g, m.astype(np.float32) / 255, r, 1e-4)
        band = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)), np.ones((2 * r + 1,) * 2, np.uint8))
        a = np.clip((a - 0.5) * 1.6 + 0.5, 0, 1)
        m = np.where(band > 0, (a * 255).astype(np.uint8), m)
    sigma = layer.feather * scale
    if sigma > 0.05:
        m = cv2.GaussianBlur(m, (0, 0), sigma)
    return 255 - m if layer.invert else m


def clean(mask: np.ndarray, fraction: float = 0.0015) -> np.ndarray:
    """Fill pinholes and drop specks smaller than a fraction of the image. Real openings are larger and stay."""
    out = (mask > 127).astype(np.uint8)
    limit = fraction * mask.size
    for value in (0, 1):
        n, lab, stats, _ = cv2.connectedComponentsWithStats((out == value).astype(np.uint8), connectivity=4)
        if n > 2:  # label 0 is the other value; keep at least the largest piece
            area = stats[:, cv2.CC_STAT_AREA].copy()
            area[0] = 0
            small = (area < limit) & (np.arange(n) > 0) & (np.arange(n) != int(area.argmax()))
            out[small[lab]] = 1 - value
    return out * 255


class MaskFiles:
    def __init__(self, project: Project, layer_id: str):
        self.dir = project.mask_dir(layer_id)

    def raw_path(self, frame: int) -> Path:
        return self.dir / "raw" / f"{frame:06d}.png"

    def key_path(self, frame: int) -> Path:
        return self.dir / "key" / f"{frame:06d}.png"

    def read(self, frame: int) -> np.ndarray | None:
        m = read_gray(self.key_path(frame))
        return m if m is not None else read_gray(self.raw_path(frame))

    def write(self, frame: int, mask: np.ndarray, key: bool = False) -> None:
        p = self.key_path(frame) if key else self.raw_path(frame)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_png(p, mask)

    def frames(self) -> list[int]:
        out = {int(f.stem) for sub in ("raw", "key") for f in (self.dir / sub).glob("[0-9]*.png")}
        return sorted(out)

    def keys(self) -> list[int]:
        return sorted(int(f.stem) for f in (self.dir / "key").glob("[0-9]*.png"))

    def signature(self) -> list:
        return [(f.name, f.stat().st_mtime_ns) for sub in ("raw", "key") for f in sorted((self.dir / sub).glob("*.png"))]


def exclusion(project: Project, info: dict):
    """Tracking mask from excluded layers and drawn regions, plus a signature for cache keys."""
    regions = project.data["exclude_regions"]
    layers = [x for x in project.layers() if x.exclude_from_tracking]
    files = [MaskFiles(project, x.id) for x in layers]
    if not regions and not layers:
        return None, None

    def fn(frame: int, w: int, h: int) -> np.ndarray:
        m = np.full((h, w), 255, np.uint8)
        for r in regions:
            if r.get("frames") and not r["frames"][0] <= frame <= r["frames"][1]:
                continue
            cv2.fillPoly(m, [np.round(np.array(r["polygon"]) * [w, h]).astype(np.int32)], 0)
        for x, f in zip(layers, files):
            a = f.read(frame)
            if a is None:
                continue
            a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
            if x.invert:
                a = 255 - a
            pad = max(3, w // 160)  # features on the outline belong to the moving object
            m[cv2.dilate(a, np.ones((2 * pad + 1,) * 2, np.uint8)) > 100] = 0
        return m

    return fn, {"regions": regions, "layers": [(x.id, x.invert, f.signature()) for x, f in zip(layers, files)]}
