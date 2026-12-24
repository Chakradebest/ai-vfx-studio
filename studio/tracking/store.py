"""Track observations on disk, memory mapped so long clips do not fill RAM.

Observations are sorted by frame, then by track id:
    frame.npy  int32    source frame number
    track.npy  int32    track id
    xy.npy     float32  position in full-resolution pixels, first pixel center at (0.5, 0.5)
    index.npz           frames, first (offset of each frame), sharpness, flow, survival, cuts
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from studio.storage.files import read_json


class TrackStore:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.meta = read_json(self.folder / "meta.json", {})
        self.frame = np.load(self.folder / "frame.npy", mmap_mode="r")
        self.track = np.load(self.folder / "track.npy", mmap_mode="r")
        self.xy = np.load(self.folder / "xy.npy", mmap_mode="r")
        with np.load(self.folder / "index.npz") as z:
            self.frames = z["frames"]
            self.first = z["first"]
            self.sharpness = z["sharpness"]
            self.flow = z["flow"]
            self.survival = z["survival"]
            self.cuts = z["cuts"]

    @staticmethod
    def exists(folder: Path) -> bool:
        return (Path(folder) / "meta.json").exists()

    def position(self, frame: int) -> int:
        """Index of the nearest tracked frame."""
        i = int(np.searchsorted(self.frames, frame))
        if i >= len(self.frames) or (i > 0 and frame - self.frames[i - 1] <= self.frames[i] - frame):
            i -= 1
        return max(0, i)

    def at(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Track ids and positions at tracked frame index i."""
        a, b = self.first[i], self.first[i + 1]
        return np.asarray(self.track[a:b]), np.asarray(self.xy[a:b])

    def lengths(self) -> np.ndarray:
        if not hasattr(self, "_len"):
            self._len = np.bincount(self.track, minlength=self.meta["tracks"]) if len(self.track) else np.zeros(0, int)
        return self._len

    def history(self, track_id: int) -> tuple[np.ndarray, np.ndarray]:
        m = np.flatnonzero(np.asarray(self.track) == track_id)
        return np.asarray(self.frame[m]), np.asarray(self.xy[m])

    def segments(self) -> list[tuple[int, int]]:
        """Tracked-frame index ranges between scene cuts, inclusive."""
        b = [0, *[int(np.searchsorted(self.frames, c)) for c in self.cuts], len(self.frames)]
        return [(b[i], b[i + 1] - 1) for i in range(len(b) - 1) if b[i + 1] > b[i]]
