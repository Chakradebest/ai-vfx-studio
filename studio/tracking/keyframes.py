"""Choose a small set of sharp, well separated frames for the reconstruction."""

from __future__ import annotations

import numpy as np

from studio.tracking.store import TrackStore


def select_keyframes(st: TrackStore, a: int, b: int, width: int, max_keyframes: int = 400, density: float = 1.0) -> np.ndarray:
    """Indices into st.frames between a and b inclusive.

    A new keyframe is due when the tracked points moved far enough or too many of them were lost.
    The threshold adapts to the total motion so short, slow shots still get enough keyframes.
    """
    path = float(st.flow[a + 1:b + 1].sum())
    want = np.clip(path / (0.03 * width) * density, 14, max_keyframes)
    limit = max(path / want, 0.35)
    window = max(1, (b - a) // 200)
    keys = [a]
    ids0, xy0 = st.at(a)
    i = a + 1
    last_i = a
    while i <= b:
        ids, xy = st.at(i)
        _, i0, i1 = np.intersect1d(ids0, ids, assume_unique=True, return_indices=True)
        common = len(i0) / max(1, len(ids0))
        disp = float(np.median(np.linalg.norm(xy[i1] - xy0[i0], axis=1))) if len(i0) else np.inf
        moved = float(st.flow[last_i + 1:i + 1].sum())
        if (disp > limit or common < 0.55 or moved > 2.5 * limit) and i - last_i >= 1:
            lo, hi = max(last_i + 1, i - window), min(b, i + window)
            j = lo + int(np.argmax(st.sharpness[lo:hi + 1])) if window > 1 else i
            keys.append(j)
            ids0, xy0 = st.at(j)
            last_i = j
            i = j + 1
        else:
            i += 1
    if keys[-1] != b:
        if b - keys[-1] < 2 and len(keys) > 2:
            keys[-1] = b
        else:
            keys.append(b)
    return np.array(keys)
