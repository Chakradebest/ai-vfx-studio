"""Outlines of something small, with a window that travels along with it.

The mask model sees every picture shrunk to 1024 pixels. A car far away is then a few dots, and is lost. In a window cut from the full
picture around it, it is large, and it stays in the middle however it or the camera moves.
"""

from __future__ import annotations

import cv2
import numpy as np

from studio.compositing.matte import MaskFiles, mask_size
from studio.jobs.context import JobContext
from studio.media.stream import FrameStream
from studio.motion.follow import box_of
from studio.segmentation.propagate import reversed_frames
from studio.segmentation.sam import SamEngine, Track, to_mask

SMALL = 0.12  # of the width of the picture
LOST = 10  # frames


class Window:
    """A square cut out of the full picture."""

    def __init__(self, mid: np.ndarray, side: float):
        self.side = int(max(96, round(side)))
        self.at = np.round(mid - self.side / 2).astype(int)

    def cut(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        x, y, n = *self.at, self.side
        pad = [max(0, -y), max(0, y + n - h), max(0, -x), max(0, x + n - w)]
        part = img[max(0, y):max(0, min(h, y + n)), max(0, x):max(0, min(w, x + n))]
        return cv2.copyMakeBorder(part, *pad, cv2.BORDER_REPLICATE) if any(pad) and part.size else part

    def place(self, m: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        w, h = size
        out = np.zeros((h, w), np.uint8)
        x, y, n = *self.at, self.side
        x0, y0, x1, y1 = max(0, x), max(0, y), min(w, x + n), min(h, y + n)
        if x1 > x0 and y1 > y0:
            out[y0:y1, x0:x1] = m[y0 - y:y1 - y, x0 - x:x1 - x]
        return out


def is_small(mask: np.ndarray) -> bool:
    b = box_of(mask)
    return b is not None and max(b[2:] - b[:2]) < SMALL * mask.shape[1]


def outline(eng: SamEngine, full: np.ndarray, box: list) -> np.ndarray:
    """The object in a roughly drawn small box, 0..1, looked at in a window. Returns a mask of the full picture."""
    h, w = full.shape[:2]
    b = np.array(box) * [w, h, w, h]
    win = Window((b[:2] + b[2:]) / 2, 4.0 * max(b[2:] - b[:2]))
    q = (b - np.tile(win.at, 2)) / win.side
    return win.place(eng.grab(win.cut(full), np.clip(q, 0, 1).tolist()), (w, h))


def follow_close(eng: SamEngine, info: dict, pts, files: MaskFiles, key: int, mask: np.ndarray, first: int, last: int, ctx: JobContext) -> None:
    """Write its mask for every frame around the key frame, until it is gone. mask is of the full picture."""
    w, h = info["width"], info["height"]
    out = mask_size(info)
    start = box_of(mask)
    shrink = min(1.0, 2560 / w)  # more than this no longer helps, and 4K pictures are slow to read
    done, total = [0], max(1, last - first)

    def sweep(frames, reverse: bool) -> None:
        b = start.astype(float)
        mid, side, speed = (b[:2] + b[2:]) / 2, float(max(b[2:] - b[:2])), np.zeros(2)
        track, gone = None, 0
        for f, rgb in frames:
            ctx.check()
            done[0] += 1
            s = rgb.shape[1] / w
            if track is None:
                win = Window(mid * s, 5 * side * s)
                m = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
                track = Track({f: eng.memory_of(eng.look(win.cut(rgb)), win.cut(m))})
                continue
            win = Window((mid + speed) * s, 5 * side * s)
            part = win.cut(rgb)
            if part.size == 0 or part.shape[0] != part.shape[1]:
                break
            logits = eng.find(track, eng.look(part), f, reverse)
            m = to_mask(logits, part.shape[:2], cv2.resize(part, (1024, 1024), interpolation=cv2.INTER_LINEAR))
            b = box_of(m)
            on = 0 if b is None else max(b[2:] - b[:2]) / s
            if b is None or not 0.45 * side < on < 2.2 * side:
                gone += 1
                if gone >= LOST:
                    break
                mid = mid + speed
                continue
            gone = 0
            ys, xs = np.nonzero(m)
            new = (np.array([xs.mean(), ys.mean()]) + win.at) / s
            speed = 0.6 * speed + 0.4 * (new - mid)
            mid, side = new, 0.9 * side + 0.1 * on
            files.write(f, cv2.resize(win.place(m, (rgb.shape[1], rgb.shape[0])), out, interpolation=cv2.INTER_AREA))
            ctx.progress(min(1.0, done[0] / total), f"Frame {f}", frame=f)
            if not (0 <= mid[0] < w and 0 <= mid[1] < h):
                break

    size = (round(w * shrink / 2) * 2, round(h * shrink / 2) * 2)
    with ctx.stage("Following it closely"):
        sweep(FrameStream(info, pts, key, last, 1, size, "rgb24"), False)
        if key > first:
            sweep(reversed_frames(info, pts, key, first, 1, size, 24), True)
