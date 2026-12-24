import numpy as np
import pytest

from studio.compositing.matte import clean, finish
from studio.core.camera import Intrinsics
from studio.depth.align import fit_frame, to_scene_depth
from studio.media.images import read_exr, read_gray, write_exr, write_png
from studio.reconstruction.alignment import fit_plane, rotate_z, set_distance, set_ground, set_origin
from studio.segmentation.propagate import between
from studio.storage.project import MaskLayer

RNG = np.random.default_rng(0)


def square(a=40, b=80, n=120):
    m = np.zeros((n, n), np.uint8)
    m[a:b, a:b] = 255
    return m


def layer(**k):
    return MaskLayer("a", "a", "#fff", **{"feather": 0, **k})


def test_expand_erode_invert_feather():
    m = square()
    assert finish(m, layer(expand=5))[37, 60] == 255 and finish(m, layer(expand=-5))[42, 60] == 0
    assert finish(m, layer(expand=10), scale=0.5)[36, 60] == 255 and finish(m, layer(expand=10), scale=0.5)[33, 60] == 0
    np.testing.assert_array_equal(finish(m, layer(invert=True)), 255 - m)
    f = finish(m, layer(feather=3))
    assert 100 < f[60, 40] < 160 and f[60, 60] == 255
    np.testing.assert_array_equal(finish(m, layer()), m)


def test_edge_refinement_moves_the_outline_to_the_image_edge():
    rgb = np.full((120, 120, 3), 30, np.uint8)
    rgb[40:80, 40:80] = 220
    rough = square(37, 83)
    err = lambda a: np.abs(a.astype(int) - square().astype(int)).mean()  # noqa: E731
    assert err(finish(rough, layer(refine_edges=True), rgb)) < 0.5 * err(rough)


def test_clean_fills_pinholes_but_keeps_openings():
    m = square(10, 110)
    m[50:52, 50:52] = 0
    m[2:4, 2:4] = 255
    m[70:95, 70:95] = 0
    c = clean(m)
    assert c[51, 51] == 255 and c[3, 3] == 0 and c[80, 80] == 0


@pytest.mark.parametrize("m", [np.zeros((50, 50), np.uint8), np.full((50, 50), 255, np.uint8)])
def test_clean_handles_empty_and_full(m):
    np.testing.assert_array_equal(clean(m), m)


def test_interpolated_mask_moves_instead_of_fading():
    a, b = np.zeros((60, 100), np.uint8), np.zeros((60, 100), np.uint8)
    a[20:40, 20:40], b[20:40, 24:44] = 255, 255
    xs = np.nonzero(between(a, b, 1)[0][30])[0]
    assert abs(xs.min() - 22) <= 1 and abs(xs.max() - 41) <= 1


def test_png_and_exr_are_lossless(tmp_path):
    m = RNG.integers(0, 256, (20, 30), np.uint8)
    write_png(tmp_path / "ä b.png", m)
    np.testing.assert_array_equal(read_gray(tmp_path / "ä b.png"), m)
    z = RNG.uniform(0, 100, (20, 30)).astype(np.float32)
    write_exr(tmp_path / "z.exr", {"Y": z})
    np.testing.assert_array_equal(read_exr(tmp_path / "z.exr")["Y"], z)


def test_depth_fit_survives_hidden_points():
    pred = np.tile(np.linspace(0.2, 1.0, 200, dtype=np.float32), (100, 1))
    uv = RNG.uniform([5, 5], [195, 95], (300, 2))
    inv = 0.7 * (0.2 + 0.8 * (uv[:, 0] - 0.5) / 199) + 0.05
    z = 1 / inv
    z[:60] *= 2.5  # points behind a nearer surface
    a, b, e = fit_frame(pred, uv, z, 200, 100)
    assert a == pytest.approx(0.7, rel=0.02) and b == pytest.approx(0.05, abs=0.01) and e < 0.02
    d = to_scene_depth(pred, a, b, 50)
    assert d[50, 199] == pytest.approx(1 / 0.75, rel=0.03)
    assert to_scene_depth(pred, a, -1.0, 50).max() == 50


def test_depth_fit_refuses_inverted_or_sparse_input():
    pred = np.tile(np.linspace(1, 0.2, 200, dtype=np.float32), (100, 1))
    uv = RNG.uniform([5, 5], [195, 95], (100, 2))
    assert fit_frame(pred, uv, 1 / (0.2 + uv[:, 0] / 200), 200, 100) is None
    assert fit_frame(pred, uv[:5], np.ones(5), 200, 100) is None


def test_ground_origin_and_scale():
    p = np.c_[RNG.uniform(-3, 3, (30, 2)), np.zeros(30)] @ np.linalg.qr(RNG.normal(size=(3, 3)))[0].T + [1, 2, 3]
    m = set_ground(np.eye(4), p, p.mean(0) + np.cross(p[1] - p[0], p[2] - p[0]))
    q = p @ m[:3, :3].T + m[:3, 3]
    np.testing.assert_allclose(q[:, 2], 0, atol=1e-9)
    m = set_origin(m, q[0])
    q = p @ m[:3, :3].T + m[:3, 3]
    np.testing.assert_allclose(q[0], 0, atol=1e-9)
    m = rotate_z(set_distance(m, q[0], q[1], 2.0), 30)
    q = p @ m[:3, :3].T + m[:3, 3]
    assert np.linalg.norm(q[0] - q[1]) == pytest.approx(2)


def test_plane_fit_ignores_outliers():
    p = np.c_[RNG.uniform(-3, 3, (100, 2)), RNG.normal(0, 0.005, 100)]
    n, d, ok = fit_plane(np.r_[p, RNG.uniform(-3, 3, (40, 3))], 0.03)
    assert abs(n[2]) > 0.999 and ok[:100].mean() > 0.95


def test_theme_contrast():
    from studio.app.theme import contrast
    for bg in ("canvas", "surface", "raised", "well"):
        assert contrast("text", bg) >= 7
        for c in ("text2", "text3", "accent", "good", "warn", "bad"):
            assert contrast(c, bg) >= 4.5, (c, bg)
    assert contrast("ink", "on_ink") >= 7 and contrast("control", "surface") >= 3


def test_intrinsics_scaling():
    k = Intrinsics.simple(3840, 2160, 3000).scaled(1920, 1080)
    assert (k.fx, k.cx, k.cy) == (1500, 960, 540)
