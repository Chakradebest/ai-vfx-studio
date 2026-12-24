import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("surface", Path(__file__).parents[2] / "blender_addon/vfx_tracking_studio/surface.py")
surface = importlib.util.module_from_spec(spec)
spec.loader.exec_module(surface)
RNG = np.random.default_rng(4)
EYE = np.array([0, 0, 1.6])


def ray(to):
    return np.asarray(to, float) - EYE


def scene():
    floor = np.c_[RNG.uniform(-4, 4, 400), RNG.uniform(1, 9, 400), RNG.normal(0, 0.005, 400)]
    wall = np.c_[RNG.uniform(1, 3, 200), RNG.normal(4, 0.005, 200), RNG.uniform(0, 2.5, 200)]
    table = np.c_[RNG.uniform(-2, -1, 80), RNG.uniform(3, 4, 80), RNG.normal(0.8, 0.004, 80)]
    return np.concatenate([floor, wall, table])


def test_clicks_land_on_the_real_surface():
    p = scene()
    for target, kind, normal in (((-0.5, 5, 0), "floor", (0, 0, 1)), ((2, 4, 1.3), "surface", (0, -1, 0)), ((-1.5, 3.5, 0.8), "surface", (0, 0, 1))):
        for known in (True, False):
            at, n, k, sure = surface.surface_at(p, EYE, ray(target), floor=known)
            assert np.linalg.norm(at - target) < 0.06, (target, at)
            assert n @ normal > 0.98 and k == (kind if known else "surface")


def test_a_nearer_surface_hides_the_one_behind():
    p = scene()
    box = np.c_[RNG.uniform(1.6, 2.2, 14), RNG.normal(2.5, 0.003, 14), RNG.uniform(1.0, 1.6, 14)]
    at, _, _, _ = surface.surface_at(np.concatenate([p, box]), EYE, ray((1.9, 2.5, 1.3)))
    assert abs(at[1] - 2.5) < 0.03


def test_a_click_beside_an_edge_is_not_called_sure():
    left = np.c_[RNG.uniform(-2, 0, 120), RNG.normal(3, 0.004, 120), RNG.uniform(0.6, 2.6, 120)]
    right = np.c_[RNG.uniform(0, 4, 160), RNG.normal(6, 0.006, 160), RNG.uniform(-0.4, 3.6, 160)]
    p = np.concatenate([left, right])
    assert not surface.surface_at(p, EYE, ray((0, 3, 1.6)))[3]
    assert surface.surface_at(p, EYE, ray((-1, 3, 1.6)))[3] and surface.surface_at(p, EYE, ray((2, 6, 1.6)))[3]


def test_no_points_means_no_guess():
    assert surface.surface_at(np.array([[5.0, 1, 1]]), EYE, ray((-3, 5, 2))) is None
    assert surface.surface_at(np.zeros((0, 3)), EYE, ray((0, 5, 0))) is None
    at, _, kind, sure = surface.surface_at(np.array([[0.1, 5, 1.6]]), EYE, ray((0, 5, 1.6)))
    assert kind == "point" and not sure and abs(at[1] - 5) < 0.02


def test_objects_stand_on_the_surface():
    c = np.array([[x, y, z] for x in (7, 8) for y in (-1, 1) for z in (3, 4)], float)
    moved = c + surface.rest_on(c, np.array([1.0, 2.0, 0.5]), surface.UP)
    np.testing.assert_allclose([moved[:, 2].min(), *moved.mean(0)[:2]], [0.5, 1, 2])
    moved = c + surface.rest_on(c, np.array([1.0, 2.0, 0.5]), np.array([0, -1.0, 0]))
    np.testing.assert_allclose([moved[:, 1].max(), moved.mean(0)[0], moved.mean(0)[2]], [2, 1, 0.5])
