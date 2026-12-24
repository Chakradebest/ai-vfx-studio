"""Random access to frames for the viewer, with a memory-bounded cache."""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from studio.media.images import read_image
from studio.media.probe import sequence_files


class FrameServer:
    """Decode any frame by number. Use from one thread at a time."""

    def __init__(self, info: dict, pts: np.ndarray, max_side: int = 1920, cache_mb: int = 512):
        self.info, self.pts = info, pts
        self.max_side = max_side
        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.budget = cache_mb * 1024 * 1024
        self.used = 0
        self._c = self._it = None
        self._next = -1
        self._files = sequence_files(Path(info["path"])) if info["kind"] == "sequence" else None

    def close(self) -> None:
        if self._c is not None:
            self._c.close()
        self._c = self._it = None
        self.cache.clear()
        self.used = 0

    def get(self, n: int) -> np.ndarray:
        n = int(min(max(n, 0), len(self.pts) - 1))
        if n in self.cache:
            self.cache.move_to_end(n)
            return self.cache[n]
        if self._files:
            self._store(n, self._shrink(read_image(self._files[n])))
        else:
            self._decode_to(n)
        return self.cache[n]

    def _shrink(self, img: np.ndarray) -> np.ndarray:
        s = self.max_side / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return img

    def _store(self, n: int, img: np.ndarray) -> None:
        if n in self.cache:
            return
        self.cache[n] = img
        self.used += img.nbytes
        while self.used > self.budget and len(self.cache) > 1:
            _, old = self.cache.popitem(last=False)
            self.used -= old.nbytes

    def _open(self) -> None:
        import av
        self._c = av.open(self.info["path"])
        self._st = self._c.streams[self.info["stream_index"]]
        self._st.codec_context.thread_type = "AUTO"

    def _decode_to(self, n: int) -> None:
        if self._c is None:
            self._open()
        if self._it is None or not (self._next <= n <= self._next + 24):
            tb = self._st.time_base
            self._c.seek(int(self.pts[n] / float(tb)), stream=self._st, backward=True)
            self._it = self._c.decode(self._st)
        for f in self._it:
            if f.pts is None:
                continue
            t = float(f.pts * f.time_base)
            i = int(np.argmin(np.abs(self.pts - t))) if len(self.pts) < 64 else self._locate(t)
            self._next = i + 1
            if i >= n - 12 or i == n:  # keep a few frames before the target, for stepping back
                self._store(i, self._convert(f))
            if i >= n:
                if n not in self.cache:  # timestamp hole: show the nearest decoded frame
                    self._store(n, self.cache[i])
                return
        self._it = None
        if n not in self.cache:
            last = next(reversed(self.cache), None)
            self._store(n, self.cache[last] if last is not None else
                        np.zeros((self.info["height"], self.info["width"], 3), np.uint8))

    def _locate(self, t: float) -> int:
        j = int(np.searchsorted(self.pts, t))
        if j == 0:
            return 0
        if j >= len(self.pts):
            return len(self.pts) - 1
        return j if self.pts[j] - t < t - self.pts[j - 1] else j - 1

    def _convert(self, f) -> np.ndarray:
        s = min(1.0, self.max_side / max(f.width, f.height))
        w, h = max(2, round(f.width * s)), max(2, round(f.height * s))
        img = f.to_ndarray(format="rgb24", width=w, height=h)
        k = {90: 3, 180: 2, 270: 1}.get(self.info["rotation"], 0)  # np.rot90 turns counter-clockwise
        return np.ascontiguousarray(np.rot90(img, k)) if k else img
