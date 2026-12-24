"""The floor decides whether objects stand still, so it is tested on its own. World here is Y down, as in the solver."""

import numpy as np
import pytest

from studio.core.transforms import apply_similarity, rotvec_to_matrix
from studio.reconstruction.alignment import auto_align

RNG = np.random.default_rng(8)


def cameras(n=40, pitch=0.0, turn=0.3, height=1.6, climb=0.0):
    s = np.linspace(-1, 1, n)
    c = np.stack([1.5 * s, 1.6 - height - climb * (s + 1) / 2, 0.2 * s], 1)
    r_cw = np.stack([rotvec_to_matrix(np.array([[0, turn * a, 0]]))[0] @ rotvec_to_matrix(np.array([[-pitch, 0, 0]]))[0] for a in s])
    return np.swapaxes(r_cw, 1, 2), c


def patch(n, x, y, z, noise=0.004):
    p = np.stack([RNG.uniform(*a, n) if a[0] != a[1] else np.full(n, a[0]) for a in (x, y, z)], 1)
    return p + RNG.normal(0, noise, p.shape)


WALL, SIDE = patch(700, (-4, 4), (-2, 1.5), (8, 8)), patch(200, (2, 2.6), (-0.5, 1.5), (4, 4))


def height_of(xyz, r, c, at=(0.5, 1.6, 5.0)):
    m, info = auto_align(r, c, xyz, np.ones(len(xyz)))
    up = apply_similarity(m, np.array([[0, 0, 0], [0, -1.0, 0]]))
    d = np.diff(up, axis=0)[0]
    return info, apply_similarity(m, np.array([at]))[0, 2] / np.linalg.norm(d), np.degrees(np.arccos(d[2] / np.linalg.norm(d)))


@pytest.mark.parametrize("floor,pitch", [((-3, 3, 2, 8, 500), 0), ((-3, 3, 6, 8, 45), 0), ((-3, 3, 2, 8, 300), 0.6)], ids=["wide", "strip", "looking down"])
def test_floor_is_found_exactly(floor, pitch):
    x0, x1, z0, z1, n = floor
    r, c = cameras(pitch=pitch)
    info, z, tilt = height_of(np.concatenate([WALL, SIDE, patch(n, (x0, x1), (1.6, 1.6), (z0, z1))]), r, c)
    assert info["ground"] and abs(z) < 0.03 and tilt < 0.6


def test_a_table_is_not_the_floor():
    r, c = cameras()
    table, floor = patch(400, (-1.5, 1.5), (0.8, 0.8), (3, 5)), patch(150, (-3, 3), (1.6, 1.6), (2, 8))
    info, z, _ = height_of(np.concatenate([WALL, table, floor]), r, c)
    assert info["ground"] and abs(z) < 0.02


def test_no_floor_in_view_is_admitted():
    r, c = cameras()
    info, _, _ = height_of(np.concatenate([WALL, SIDE]), r, c)
    assert not info["ground"] and "No floor" in info["note"]


def test_flying_cameras_get_a_sensible_size():
    r, c = cameras(pitch=0.7, height=30, climb=25, turn=1.0)
    c[:, 0] *= 20
    streets = patch(500, (-40, 40), (1.6, 1.6), (10, 80), 0.05)
    roof = patch(600, (-8, 8), (-6.4, -6.4), (30, 42), 0.05)
    info, z, _ = height_of(np.concatenate([streets, roof]), r, c)
    assert info["ground"] and abs(z) < 0.3 and "30 m" in info["note"]
