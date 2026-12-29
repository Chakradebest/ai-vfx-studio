"""Feature points on one masked object, followed through the clip at the best resolution the footage has."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from studio.jobs.context import JobContext
from studio.media.stream import FrameStream, fit_size

MOST = 420  # points at a time
LK = {"winSize": (21, 21), "maxLevel": 4, "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.005)}
NEAR = {"winSize": (21, 21), "maxLevel": 1, "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.003), "flags": cv2.OPTFLOW_USE_INITIAL_FLOW}


@dataclass
class Tracks:
    frame: np.ndarray  # per observation
    point: np.ndarray
    xy: np.ndarray  # source pixels
    count: int  # number of points

    def keep(self, on: np.ndarray) -> Tracks:
        """Only these observations, with points numbered anew."""
        ids, p = np.unique(self.point[on], return_inverse=True)
        return Tracks(self.frame[on], p, self.xy[on], len(ids))


@dataclass
class Pictures:
    """The surroundings of the object on every frame, in gray, and how many source pixels one of theirs is."""

    scale: float
    of: dict  # frame: (x0, y0, picture, mask)


def box_of(mask: np.ndarray) -> np.ndarray | None:
    """x0, y0, x1, y1 of a mask, or None when it is empty."""
    x, y = np.flatnonzero((mask > 127).any(0)), np.flatnonzero((mask > 127).any(1))
    return np.array([x[0], y[0], x[-1] + 1, y[-1] + 1]) if len(x) and len(y) else None


def follow(info: dict, pts, mask_of: Callable[[int], np.ndarray | None], first: int, last: int, ctx: JobContext) -> tuple[Tracks, Pictures]:
    w, h = info["width"], info["height"]
    # A small object needs every pixel of the source; for a large one half of 4K is plenty.
    size = fit_size(w, h, 1920)
    sides = []
    for f in np.unique(np.linspace(first, last, 12).astype(int)):
        m = mask_of(int(f))
        b = None if m is None else box_of(m)
        if b is not None:
            sides.append(max(b[2:] - b[:2]) / m.shape[1] * size[0])
    if sides and np.median(sides) < 420 and w > size[0]:
        size = (w, h)
    sw, sh = size
    scale = w / sw
    out: list[tuple[int, np.ndarray, np.ndarray]] = []
    pics = Pictures(scale, {})
    before = None  # picture, box, points, numbers
    anchor: dict = {}
    total = 0
    for n, (f, gray) in enumerate(FrameStream(info, pts, first, last, 1, size, "gray")):
        ctx.check()
        ctx.progress((n + 1) / (last - first + 1), f"Frame {f}")
        gray = gray.reshape(sh, sw)
        m = mask_of(f)
        b = None if m is None else box_of(m)
        if b is None:
            before = None
            continue
        on = cv2.resize(m, (sw, sh), interpolation=cv2.INTER_LINEAR) if m.shape != (sh, sw) else m
        b = box_of(on)
        if b is None:
            before = None
            continue
        side = int(max(b[2:] - b[:2]))
        inset = int(np.clip(side // 60, 1, 4))  # an outline belongs half to the background
        inner = cv2.erode(on, np.ones((2 * inset + 1,) * 2, np.uint8), borderValue=0)
        pad = 30
        u0, v0, u1, v1 = max(0, b[0] - pad), max(0, b[1] - pad), min(sw, b[2] + pad), min(sh, b[3] + pad)
        pics.of[f] = int(u0), int(v0), gray[v0:v1, u0:u1].copy(), on[v0:v1, u0:u1].copy()
        xy, ids = np.zeros((0, 2), np.float32), np.zeros(0, int)
        if before is not None and len(before[2]):
            old, ob, oxy, oid = before
            pad = 24 + side // 4
            x0, y0 = (np.maximum(np.minimum(ob[:2], b[:2]) - pad, 0)).astype(int)
            x1, y1 = (np.minimum(np.maximum(ob[2:], b[2:]) + pad, [sw, sh])).astype(int)
            c = np.array([x0, y0], np.float32)
            a, z = old[y0:y1, x0:x1], gray[y0:y1, x0:x1]
            p = (oxy - c)[:, None].astype(np.float32)
            # The outline says roughly where everything went.
            guess = p + ((b[:2] + b[2:] - ob[:2] - ob[2:]) / 2).astype(np.float32)
            q, ok, _ = cv2.calcOpticalFlowPyrLK(a, z, p, guess.copy(), **{**LK, "flags": cv2.OPTFLOW_USE_INITIAL_FLOW})
            back, ok2, _ = cv2.calcOpticalFlowPyrLK(z, a, q, p.copy(), **{**LK, "flags": cv2.OPTFLOW_USE_INITIAL_FLOW})
            good = (ok.ravel() > 0) & (ok2.ravel() > 0) & (np.linalg.norm(back - p, axis=2).ravel() < 0.4)
            xy, ids = q[good, 0] + c, oid[good]
            xy = _settle(xy, ids, gray, anchor, f, sw, sh)
            i = np.clip(np.round(xy).astype(int), 0, [sw - 1, sh - 1])
            good = inner[i[:, 1], i[:, 0]] > 127
            xy, ids = xy[good], ids[good]
        room = MOST - len(xy)
        if room > MOST // 5 or len(xy) < 40:
            free = inner.copy()
            gap = max(4, int(np.sqrt((inner > 127).sum() / MOST) * 0.75))
            for x, y in xy:
                cv2.circle(free, (int(x), int(y)), gap, 0, -1)
            x0, y0, x1, y1 = b
            new = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], room, 0.004, gap, mask=(free[y0:y1, x0:x1] > 127).astype(np.uint8) * 255, blockSize=5)
            if new is not None:
                new = new.reshape(-1, 2) + np.array([x0, y0], np.float32)
                k = np.arange(total, total + len(new))
                total += len(new)
                xy, ids = np.concatenate([xy, new]), np.concatenate([ids, k])
                for i, q in zip(k, new):
                    anchor[i] = _patch(gray, q, f)
        live = set(ids.tolist())
        for i in [i for i in anchor if i not in live]:
            del anchor[i]
        out.append((f, ids, xy * scale))
        before = gray, b, xy, ids
    if not out:
        return Tracks(np.zeros(0, int), np.zeros(0, int), np.zeros((0, 2)), 0), pics
    frame = np.concatenate([np.full(len(i), f) for f, i, _ in out])
    point, xy = np.concatenate([i for _, i, _ in out]), np.concatenate([x for _, _, x in out]).astype(float)
    long = np.bincount(point, minlength=total) >= 4
    return Tracks(frame, point, xy, total).keep(long[point]), pics


R = 26  # half size of a remembered patch


def _patch(gray: np.ndarray, q: np.ndarray, f: int):
    return cv2.getRectSubPix(gray, (2 * R + 1, 2 * R + 1), (float(q[0]), float(q[1]))), f


def _settle(xy: np.ndarray, ids: np.ndarray, gray: np.ndarray, anchor: dict, f: int, sw: int, sh: int) -> np.ndarray:
    """Small errors add up from frame to frame. So every point is compared again with how it looked some frames ago."""
    out = xy.copy()
    mid = np.float32([[[R, R]]])
    for n, (q, i) in enumerate(zip(xy, ids)):
        if not (0 <= q[0] < sw and 0 <= q[1] < sh):
            continue
        now = cv2.getRectSubPix(gray, (2 * R + 1, 2 * R + 1), (float(q[0]), float(q[1])))
        then, since = anchor[i]
        p, ok, _ = cv2.calcOpticalFlowPyrLK(then, now, mid, mid.copy(), **NEAR)
        d = p[0, 0] - R
        if ok[0, 0] and np.abs(d).max() < 1.2:
            out[n] = q + d
        if f - since >= 12:  # it slowly looks different as the object turns
            anchor[i] = cv2.getRectSubPix(gray, (2 * R + 1, 2 * R + 1), (float(out[n][0]), float(out[n][1]))), f
    return out
