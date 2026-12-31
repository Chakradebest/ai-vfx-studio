"""Dense, consistent distances for a set of views of a solved shot.

Every view is compared with four others by plane sweep, which measures real distances wherever the picture has structure. The AI depth
map only guides it on flat areas and fills what could not be measured, bent so that it fits the measured surroundings.
Everything is in scene coordinates: Z up, in meters when the scale is known.
"""

from __future__ import annotations

import functools
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from studio.ai.runtime import Graph, provider
from studio.jobs.context import JobContext
from studio.tracking.solver import UNSOLVED, Solve

W, H = 1024, 576  # every view is brought to this size, whatever its shape; the intrinsics follow
COARSE = (512, 288)


@dataclass
class View:
    frame: int
    k: np.ndarray  # 3 x 3 for the W x H picture without lens distortion
    r: np.ndarray  # scene to camera
    t: np.ndarray
    rgb: np.ndarray | None = None
    depth: np.ndarray | None = None
    measured: np.ndarray | None = None  # where the distance was measured and confirmed by other views
    others: list[int] = field(default_factory=list)
    soft: np.ndarray | None = None  # the picture without fine detail
    passing: np.ndarray | None = None  # things that move, such as driving cars; they are no part of the scene

    @property
    def eye(self) -> np.ndarray:
        return -self.r.T @ self.t

    def rays(self, w: int = W, h: int = H) -> np.ndarray:
        """Scene directions through every pixel, one unit deep along the view axis."""
        x, y = np.meshgrid((np.arange(w) + 0.5) * W / w, (np.arange(h) + 0.5) * H / h)
        c = np.stack([(x - self.k[0, 2]) / self.k[0, 0], (y - self.k[1, 2]) / self.k[1, 1], np.ones_like(x)], -1)
        return (c @ self.r).astype(np.float32)

    def points(self) -> np.ndarray:
        return self.eye.astype(np.float32) + self.rays() * self.depth[..., None]

    def project(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = p @ self.r.T.astype(np.float32) + self.t.astype(np.float32)
        z = q[..., 2]
        s = np.maximum(z, 1e-6)
        return np.stack([q[..., 0] / s * self.k[0, 0] + self.k[0, 2], q[..., 1] / s * self.k[1, 1] + self.k[1, 2]], -1), z


def scene_cameras(solve: Solve, alignment: np.ndarray):
    """Rotations and translations from scene coordinates to the cameras, and the size of a solver unit in the scene."""
    s = float(np.cbrt(np.linalg.det(alignment[:3, :3])))
    rot = alignment[:3, :3] / s
    r = solve.r @ rot.T
    eyes = solve.centers @ alignment[:3, :3].T + alignment[:3, 3]
    return r, -np.einsum("nij,nj->ni", r, eyes), eyes, s


def choose(solve: Solve, r: np.ndarray, t: np.ndarray, eyes: np.ndarray, xyz: np.ndarray, most: int = 64) -> list[int]:
    """Solve indices of views spread evenly over the camera's movement."""
    ok = np.flatnonzero(solve.status != UNSOLVED)
    z = np.array([np.median(q[q > 0]) if (q := (xyz @ r[i, 2] + t[i, 2])).max() > 0 else np.nan for i in ok[:: max(1, len(ok) // 40)]])
    far = float(np.nanmedian(z))
    move = np.linalg.norm(np.diff(eyes[ok], axis=0), axis=1) / far
    turn = np.arccos(np.clip(np.einsum("ij,ij->i", r[ok][1:, 2], r[ok][:-1, 2]), -1, 1))
    way = np.r_[0, np.cumsum(move / 0.05 + 0.3 * turn / np.radians(6))]
    n = int(np.clip(np.ceil(way[-1]) + 1, 6, most))
    return sorted({int(ok[int(np.argmin(np.abs(way - x)))]) for x in np.linspace(0, way[-1], n)})


def partners(views: list[View], xyz: np.ndarray) -> None:
    """For each view the four others that see the same things from a usefully different place."""
    seen, dirs = [], []
    for v in views:
        uv, z = v.project(xyz.astype(np.float32))
        seen.append((z > 0) & (uv > 0).all(1) & (uv[:, 0] < W) & (uv[:, 1] < H))
        d = xyz - v.eye
        dirs.append(d / np.linalg.norm(d, axis=1, keepdims=True))
    for i, v in enumerate(views):
        score = []
        for j in range(len(views)):
            both = seen[i] & seen[j]
            if i == j or both.sum() < 15:
                score.append(-1.0)
                continue
            a = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", dirs[i][both], dirs[j][both]), -1, 1)))
            good = np.where(a < 5, np.exp(-((a - 5) ** 2) / 8), np.exp(-((a - 5) ** 2) / 200))  # near 5 degrees is best
            score.append(float(good.sum() / seen[i].sum()))
        best = np.argsort(score)[::-1][:4]
        v.others = [int(j) for j in best if score[j] > 0.02]


class Stereo:
    def __init__(self):
        here = Path(__file__).parent
        gpu = provider() is not None
        self.match = {n: Graph(here / f"match{n}.onnx", gpu=gpu) for n in (64, 16)}
        self.pick = {n: Graph(here / f"pick{n}.onnx", gpu=gpu) for n in (64, 16)}

    def _sweep(self, n: int, v: View, views: list[View], w: int, h: int, near, reach, guide, trust) -> dict:
        turn, shift, pics = self._pairs(v, views, w, h)
        pic = _gray(v.rgb, w, h)[None, None]
        c = [self.match[n](keep=("alike",), picture=pic, other=pics[j:j + 1], turn=turn[j], shift=shift[j], near=near, reach=reach)["alike"] for j in range(4)]
        return self.pick[n](c0=c[0], c1=c[1], c2=c[2], c3=c[3], near=near, reach=reach, guide=guide, trust=trust)

    @staticmethod
    def _pairs(v: View, views: list[View], w: int, h: int):
        """Where the pixels of v land in the others: turn @ pixel + shift * reciprocal distance."""
        s = np.diag([w / W, h / H, 1.0])
        inv = np.linalg.inv(s @ v.k)
        ids = (v.others * 4)[:4]
        turn, shift, pics = [], [], []
        for j in ids:
            o = views[j]
            rr = o.r @ v.r.T
            turn.append(s @ o.k @ rr @ inv)
            shift.append(s @ o.k @ (o.t - rr @ v.t))
            pics.append(_gray(o.rgb, w, h))
        return np.float32(turn), np.float32(shift), np.float32(pics)[:, None]

    def measure(self, v: View, views: list[View], guide: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
        """Distance and score per pixel. guide is an expected distance map, lo and hi bound the search."""
        w, h = COARSE
        g = cv2.resize(1 / guide, (w, h), interpolation=cv2.INTER_AREA)[None].astype(np.float32)
        a, b = 1 / hi, 1 / lo
        one = np.ones((1, h, w), np.float32)
        c = self._sweep(64, v, views, w, h, one * (a + b) / 2, one * (b - a) / 2, g, one * 0.25)
        found = cv2.medianBlur(np.maximum(c["found"], a).astype(np.float32), 5)
        near = np.maximum(cv2.resize(found, (W, H), interpolation=cv2.INTER_LINEAR)[None], a).astype(np.float32)
        one = np.ones((1, H, W), np.float32)
        f = self._sweep(16, v, views, W, H, near, one * 2.5 * (b - a) / 63, (1 / guide)[None].astype(np.float32), one * 0.12)
        return 1 / np.maximum(f["found"], a), f["score"]


def _gray(rgb: np.ndarray, w: int, h: int) -> np.ndarray:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return (cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA) if g.shape != (h, w) else g).astype(np.float32) / 255


def confirm(views: list[View], raw: list[np.ndarray], scores: list[np.ndarray], least: float = 0.55) -> None:
    """Keep a measured distance only when another view, measured on its own, agrees."""
    def one(i: int) -> None:
        v = views[i]
        p = v.eye.astype(np.float32) + v.rays() * raw[i][..., None]
        votes = np.zeros((H, W), np.uint8)
        for j in v.others:
            uv, z = views[j].project(p)
            m = uv.astype(np.float32) - 0.5
            d = cv2.remap(raw[j].astype(np.float32), m[..., 0], m[..., 1], cv2.INTER_NEAREST, borderValue=0)
            votes += (np.abs(d / np.maximum(z, 1e-6) - 1) < 0.02) & (z > 0)
        v.measured = (votes >= min(2, max(1, len(v.others) - 1))) & (scores[i] > least)
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(one, range(len(views))))


def complete(v: View, raw: np.ndarray, guide: np.ndarray) -> None:
    """The full distance map: measured where possible, elsewhere the AI depth bent to fit the measurements around it."""
    m = v.measured.astype(np.float32)
    ratio = np.log(np.maximum(raw, 1e-6) / guide) * m
    fit, weight = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    small = (W // 4, H // 4)
    a, b = cv2.resize(ratio, small, interpolation=cv2.INTER_AREA), cv2.resize(m, small, interpolation=cv2.INTER_AREA)
    for s, k in ((2, 1.0), (6, 0.1), (20, 0.01), (60, 0.001)):  # near measurements first, distant ones where there is nothing nearer
        fit += k * cv2.resize(cv2.GaussianBlur(a, (0, 0), s), (W, H), interpolation=cv2.INTER_LINEAR)
        weight += k * cv2.resize(cv2.GaussianBlur(b, (0, 0), s), (W, H), interpolation=cv2.INTER_LINEAR)
    filled = guide * np.exp(np.clip(fit / np.maximum(weight, 1e-9), -1.5, 1.5))
    soft = cv2.GaussianBlur(cv2.erode(m, np.ones((3, 3), np.uint8)), (0, 0), 1.5) * m
    v.depth = np.exp(np.log(np.maximum(raw, 1e-6)) * soft + np.log(np.maximum(filled, 1e-6)) * (1 - soft)).astype(np.float32)


@functools.lru_cache(maxsize=1)
def _engine() -> Stereo:
    return Stereo()


def measure_all(views: list[View], guides: list[np.ndarray], xyz: np.ndarray, ctx: JobContext) -> None:
    st = _engine()
    raw, scores = [], []
    for i, v in enumerate(views):
        ctx.check()
        uv, z = v.project(xyz.astype(np.float32))
        z = z[(z > 0) & (uv > 0).all(1) & (uv[:, 0] < W) & (uv[:, 1] < H)]
        lo, hi = (np.percentile(z, (1, 99)) * (0.7, 1.6)) if len(z) > 20 else np.percentile(guides[i], (2, 95))
        if v.others:
            d, s = st.measure(v, views, np.clip(guides[i], lo * 0.8, hi * 4), float(lo), float(hi))
        else:
            d, s = guides[i], np.zeros((H, W), np.float32)
        raw.append(d), scores.append(s)
        ctx.progress((i + 1) / len(views), f"View {i + 1} of {len(views)}")
    confirm(views, raw, scores)
    for v, d, g in zip(views, raw, guides):
        complete(v, d, g)
