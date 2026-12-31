"""Synthetic footage with exact ground truth: camera path, focal length, distortion, depth and object masks.

Every pixel is ray cast against textured rectangles, so lens distortion and occlusion are exact rather than
warped approximations. Used by the tests, the benchmarks and the bundled example project.
"""

from __future__ import annotations

import functools
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from studio.core.camera import Intrinsics
from studio.core.transforms import rotvec_to_matrix
from studio.media.ffmpeg import popen, tool


@dataclass
class Quad:
    """Rectangle: origin corner, two edge vectors, texture. World is Y down (solver style), units are meters."""

    name: str
    o: np.ndarray
    u: np.ndarray
    v: np.ndarray
    tex: np.ndarray
    ppm: float  # texture pixels per meter
    moving: tuple | None = None  # velocity per frame, for dynamic objects


@dataclass
class Scene:
    quads: list[Quad]
    k: Intrinsics
    r_wc: np.ndarray
    t_wc: np.ndarray
    fps: float = 30.0
    focal: np.ndarray | None = None  # per frame, for zooms
    noise: float = 1.5
    blur: int = 0
    names: list[str] = field(default_factory=list)

    @property
    def frames(self) -> int:
        return len(self.r_wc)

    def intrinsics(self, i: int) -> Intrinsics:
        if self.focal is None:
            return self.k
        from dataclasses import replace
        return replace(self.k, fx=float(self.focal[i]), fy=float(self.focal[i]))


def texture(w: int, h: int, seed: int, base=(150, 140, 130), contrast: float = 1.0) -> np.ndarray:
    """Multi-scale texture with corners at many sizes, so tracking works near and far."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32) + base
    for cell, amp in ((160, 26), (54, 24), (18, 20), (7, 12)):
        n = rng.normal(0, amp, (h // cell + 2, w // cell + 2, 1)).astype(np.float32)
        n = np.repeat(n, 3, 2) * (1 + 0.25 * rng.normal(0, 1, 3).astype(np.float32))
        img += contrast * cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC).reshape(h, w, 3)
    for _ in range(int(contrast * w * h / 9000)):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        s = int(rng.integers(6, 34))
        c = tuple(float(a) for a in np.clip(np.array(base) + rng.normal(0, 60, 3), 10, 245))
        if rng.random() < 0.6:
            cv2.rectangle(img, (x, y), (x + s, y + int(rng.integers(6, 34))), c, -1)
        else:
            cv2.circle(img, (x, y), s // 2, c, -1, cv2.LINE_AA)
    return cv2.GaussianBlur(np.clip(img, 0, 255), (0, 0), 0.9).astype(np.uint8)


def quad(name, o, u, v, ppm=170, seed=0, base=(150, 140, 130), contrast=1.0, moving=None) -> Quad:
    o, u, v = (np.array(a, float) for a in (o, u, v))
    tex = texture(max(8, int(np.linalg.norm(u) * ppm)), max(8, int(np.linalg.norm(v) * ppm)), seed, base, contrast)
    return Quad(name, o, u, v, tex, ppm, moving)


def room(contrast: float = 1.0) -> list[Quad]:
    """Courtyard with a freestanding foreground wall, a crate and a far wall."""
    c = contrast
    return [
        quad("back", (-7, -3.2, 9), (14, 0, 0), (0, 4.8, 0), 110, 1, (150, 138, 122), c),
        quad("floor", (-7, 1.6, 0), (14, 0, 0), (0, 0, 9), 110, 2, (112, 116, 118), c),
        quad("left", (-7, -3.2, 0), (0, 0, 9), (0, 4.8, 0), 110, 3, (124, 140, 150), c),
        quad("right", (7, -3.2, 9), (0, 0, -9), (0, 4.8, 0), 110, 4, (152, 126, 120), c),
        quad("wall", (-0.4, -0.9, 4.2), (1.9, 0, 0), (0, 2.5, 0), 240, 5, (172, 92, 72), c),
        quad("wall_side", (1.5, -0.9, 4.2), (0, 0, 0.5), (0, 2.5, 0), 240, 6, (120, 66, 54), c),
        quad("crate_front", (-3.0, 0.5, 5.4), (1.1, 0, 0), (0, 1.1, 0), 200, 7, (96, 128, 84), c),
        quad("crate_top", (-3.0, 0.5, 6.5), (1.1, 0, 0), (0, 0, -1.1), 200, 8, (120, 152, 104), c),
        quad("crate_side", (-1.9, 0.5, 5.4), (0, 0, 1.1), (0, 1.1, 0), 200, 9, (76, 104, 66), c),
    ]


def camera_path(kind: str, n: int):
    """World-to-camera rotations and translations for named moves."""
    s = np.linspace(0, 1, n)
    z = np.zeros(n)
    wob = np.stack([0.010 * np.sin(9 * s), 0.014 * np.sin(7 * s + 1), 0.008 * np.sin(11 * s + 2)], 1)
    if kind == "walk":  # sideways past the wall, turning slightly, with hand-held movement
        c = np.stack([-1.6 + 3.2 * s, 0.05 * np.sin(14 * s), 0.35 * s], 1)
        rv = np.stack([0.03 * np.sin(5 * s), -0.10 + 0.05 * s, z], 1) + wob
    elif kind == "dolly":
        c = np.stack([0.3 * s, z, 2.2 * s], 1)
        rv = wob
    elif kind == "orbit":
        a = -0.35 + 0.7 * s
        c = np.stack([5 * np.sin(a), z - 0.2, 5 - 5 * np.cos(a)], 1)
        rv = np.stack([z, -a, z], 1) + 0.5 * wob
    elif kind == "pan":  # tripod: rotation only
        c = np.zeros((n, 3))
        rv = np.stack([0.06 * np.sin(4 * s), -0.35 + 0.7 * s, z], 1)
    elif kind == "static":
        c = np.zeros((n, 3))
        rv = np.zeros((n, 3))
    else:
        raise ValueError(kind)
    r_cw = rotvec_to_matrix(rv)
    r = np.swapaxes(r_cw, 1, 2)
    return r, -np.einsum("nij,nj->ni", r, c)


CART = 2.6  # how far the box moves in the whole clip


def make_scene(kind="walk", n=90, width=960, height=540, focal=820.0, contrast=1.0, k1=0.0, k2=0.0, fps=30.0,
               dynamic=False, zoom=None, noise=1.5, cart=False) -> Scene:
    r, t = camera_path(kind, n)
    quads = room(contrast)
    if dynamic:  # a large textured panel that moves independently of the scene
        quads.append(quad("mover", (-2.6, -1.0, 3.4), (1.5, 0, 0), (0, 2.4, 0), 220, 21, (70, 90, 160), 1.2,
                          (3.4 / n, 0, 0)))
    if cart:  # a box of 0.9 x 0.6 x 0.7 that slides over the floor
        go, x, y, z = (CART / n, 0, 0), -2.2, 1.6, 3.45
        for name, o, u, v, seed in (("front", (0, -0.6, 0), (0.9, 0, 0), (0, 0.6, 0), 31), ("top", (0, -0.6, 0.7), (0.9, 0, 0), (0, 0, -0.7), 32),
                                    ("right", (0.9, -0.6, 0), (0, 0, 0.7), (0, 0.6, 0), 33), ("left", (0, -0.6, 0.7), (0, 0, -0.7), (0, 0.6, 0), 34)):
            quads.append(quad("cart_" + name, (x + o[0], y + o[1], z + o[2]), u, v, 260, seed, (178, 128, 60), 1.2, go))
    f = None if zoom is None else np.linspace(focal, focal * zoom, n)
    return Scene(quads, Intrinsics.simple(width, height, focal, k1=k1, k2=k2), r, t, fps, f, noise)


@functools.lru_cache(maxsize=2)
def _camera_rays(k: Intrinsics) -> np.ndarray:
    n = k.undistort_normalized(k.pixel_to_normalized(k._grid(k.width, k.height)), 12)
    return np.concatenate([n, np.ones(n.shape[:2] + (1,))], -1).astype(np.float32)


def render(scene: Scene, i: int, with_noise: bool = True):
    """Return (rgb uint8, depth along the viewing axis in meters, quad index)."""
    k = scene.intrinsics(i)
    d_cam = _camera_rays(k)
    r, t = scene.r_wc[i], scene.t_wc[i]
    c = -r.T @ t
    d = d_cam @ r.astype(np.float32)  # world ray with unit z in the camera
    best = np.full(d.shape[:2], np.inf, np.float32)
    idx = np.full(d.shape[:2], -1, np.int16)
    out = np.zeros(d.shape, np.uint8)
    for q_i, q in enumerate(scene.quads):
        o = q.o + (np.array(q.moving) * i if q.moving else 0)
        nrm = np.cross(q.u, q.v)
        den = d @ nrm.astype(np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = float(nrm @ (o - c)) / den
        z = np.where(np.isfinite(z) & (z > 0) & (z < 1e4), z, -1.0).astype(np.float32)
        p = d * z[..., None] + (c - o).astype(np.float32)
        a = p @ (q.u / (q.u @ q.u)).astype(np.float32)
        b = p @ (q.v / (q.v @ q.v)).astype(np.float32)
        hit = (z > 0.05) & (z < best) & (a >= 0) & (a < 1) & (b >= 0) & (b < 1)
        if not hit.any():
            continue
        h, w = q.tex.shape[:2]
        # Approximate mip mapping keeps far surfaces from shimmering.
        lod = int(np.clip(np.round(np.log2(max(1.0, float(np.median(z[hit])) * q.ppm / k.fx))), 0, 4))
        tex = q.tex
        for _ in range(lod):
            tex = cv2.pyrDown(tex)
        th, tw = tex.shape[:2]
        smp = cv2.remap(tex, np.where(hit, a * tw - 0.5, 0).astype(np.float32),
                        np.where(hit, b * th - 0.5, 0).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[hit] = smp[hit]
        best[hit] = z[hit]
        idx[hit] = q_i
    if scene.blur:
        ker = np.zeros((scene.blur, scene.blur), np.float32)
        ker[scene.blur // 2] = 1 / scene.blur
        out = cv2.filter2D(out, -1, ker)
    if with_noise and scene.noise:
        rng = np.random.default_rng(1000 + i)
        out = np.clip(out + rng.normal(0, scene.noise, out.shape), 0, 255).astype(np.uint8)
    return out, best, idx


def write_video(scene: Scene, path: Path, crf: int = 12, extra: list[str] | None = None, codec: str = "libx264",
                pix_fmt: str = "yuv420p", workers: int = 6) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    q = ["-crf", str(crf), "-preset", "veryfast"] if codec.startswith("libx26") else []
    p = popen([tool("ffmpeg"), "-y", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{scene.k.width}x{scene.k.height}", "-r", str(scene.fps), "-i", "pipe:0",
               "-vf", f"scale=out_color_matrix=bt709:out_range=tv,format={pix_fmt}", "-c:v", codec, *q,
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", *(extra or []), str(path)],
              stdin=subprocess.PIPE)
    workers = min(workers, max(1, (os.cpu_count() or 4) - 2))
    with ThreadPoolExecutor(workers) as ex:
        for k in range(0, scene.frames, workers * 2):
            for img, _, _ in ex.map(lambda i: render(scene, i), range(k, min(scene.frames, k + workers * 2))):
                p.stdin.write(img.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg could not write the synthetic clip")
    return path


def object_mask(scene: Scene, i: int, prefix: str) -> np.ndarray:
    _, _, idx = render(scene, i, with_noise=False)
    ids = [j for j, q in enumerate(scene.quads) if q.name.startswith(prefix)]
    return np.isin(idx, ids).astype(np.uint8) * 255
