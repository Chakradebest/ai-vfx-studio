import numpy as np
import pytest

from studio.core.camera import Intrinsics, focal_mm_to_px, focal_px_to_mm, to_blender_camera
from studio.core.transforms import (
    apply_similarity,
    blender_to_cv_poses,
    cv_poses_to_blender,
    decompose_similarity,
    interpolate_poses,
    matrix_to_quat,
    quat_to_matrix,
    rotation_angle_deg,
    rotvec_to_matrix,
    similarity_matrix,
    umeyama,
)

RNG = np.random.default_rng(0)


def test_projection_matches_hand_calculation():
    k = Intrinsics.simple(1920, 1080, 1000)
    uv = k.project(np.eye(3), np.zeros(3), np.array([[0, 0, 5.0], [1, -0.5, 2.0]]))
    np.testing.assert_allclose(uv, [[960, 540], [1460, 290]])


def test_points_behind_the_camera_are_nan():
    k = Intrinsics.simple(100, 100, 100)
    assert np.isnan(k.project_camera(np.array([[0, 0, -1.0]]))).all()


@pytest.mark.parametrize("d", [(0, 0, 0, 0), (-0.25, 0.06, 0, 0), (0.15, 0, 0.001, -0.002)])
def test_distortion_round_trip(d):
    k = Intrinsics(1920, 1080, 1100, 1100, 950, 545, *d)
    uv = RNG.uniform([0, 0], [1920, 1080], (500, 2))
    n = k.undistort_normalized(k.pixel_to_normalized(uv))
    np.testing.assert_allclose(k.normalized_to_pixel(k.distort_normalized(n)), uv, atol=1e-6)


def test_distortion_matches_opencv():
    import cv2
    k = Intrinsics(1920, 1080, 1100, 1090, 950, 545, -0.2, 0.05, 0.001, -0.002)
    p = RNG.uniform([-2, -1, 3], [2, 1, 9], (100, 3))
    # OpenCV measures from the pixel center, so its principal point is half a pixel smaller.
    m = k.K.copy()
    m[:2, 2] -= 0.5
    uv, _ = cv2.projectPoints(p, np.zeros(3), np.zeros(3), m, k.dist)
    np.testing.assert_allclose(k.project_camera(p), uv.reshape(-1, 2) + 0.5, atol=1e-6)


def test_undistort_and_redistort_maps_are_inverse():
    k = Intrinsics.simple(640, 360, 500, k1=-0.15)
    ux, uy = k.undistort_map()
    r = k.undistort_pixels(np.stack([ux, uy], -1).astype(float) + 0.5)
    np.testing.assert_allclose(r, k._grid(640, 360), atol=2e-3)


def test_focal_conversion():
    assert focal_mm_to_px(36, 36, 1920) == 1920
    assert focal_px_to_mm(focal_mm_to_px(35, 23.5, 3840), 23.5, 3840) == pytest.approx(35)


def test_blender_camera_reproduces_offset_and_aspect():
    """Rebuild pixels from the Blender settings with Blender's documented formula."""
    k = Intrinsics(1920, 1080, 1500, 1800, 1000, 500)
    b = to_blender_camera(k, 36)
    fx = b.lens_mm / b.sensor_width_mm * 1920
    ratio = b.pixel_aspect_x / b.pixel_aspect_y
    assert min(b.pixel_aspect_x, b.pixel_aspect_y) == 1
    assert fx == pytest.approx(k.fx) and fx * ratio == pytest.approx(k.fy)
    assert 960 - b.shift_x * 1920 == pytest.approx(k.cx)
    assert 540 + b.shift_y * 1920 * ratio == pytest.approx(k.cy)


def test_quaternions_and_rotation_vectors():
    r = rotvec_to_matrix(RNG.normal(0, 2, (300, 3)))
    np.testing.assert_allclose(r @ np.swapaxes(r, 1, 2), np.broadcast_to(np.eye(3), r.shape), atol=1e-12)
    np.testing.assert_allclose(quat_to_matrix(matrix_to_quat(r)), r, atol=1e-10)


def test_blender_pose_round_trip_and_axes():
    r, t = rotvec_to_matrix(RNG.normal(0, 1, (20, 3))), RNG.normal(0, 3, (20, 3))
    m = cv_poses_to_blender(r, t)
    r2, t2 = blender_to_cv_poses(m)
    np.testing.assert_allclose(r2, r, atol=1e-12)
    np.testing.assert_allclose(t2, t, atol=1e-12)
    # A point ahead of the CV camera is on the -Z side of the Blender camera.
    x = (np.array([0.2, -0.3, 4.0]) - t[0]) @ r[0]
    np.testing.assert_allclose(np.linalg.inv(m[0]) @ [*x, 1], [0.2, 0.3, -4, 1], atol=1e-10)


def test_alignment_keeps_projections():
    k = Intrinsics.simple(1280, 720, 900)
    r, t = rotvec_to_matrix(np.array([[0.1, 0.4, -0.2]])), np.array([[0.3, -0.2, 0.5]])
    p = RNG.uniform([-2, -1, 4], [2, 1, 9], (50, 3))
    a = similarity_matrix(3.7, rotvec_to_matrix(np.array([0.5, -1, 2])), np.array([5, 6, 7.0]))
    r2, t2 = blender_to_cv_poses(cv_poses_to_blender(r, t, a))
    np.testing.assert_allclose(k.project(r2[0], t2[0], apply_similarity(a, p)), k.project(r[0], t[0], p), atol=1e-8)
    s, _, tt = decompose_similarity(a)
    assert s == pytest.approx(3.7) and tt == pytest.approx([5, 6, 7])


def test_umeyama_recovers_similarity():
    p = RNG.normal(0, 1, (30, 3))
    r = rotvec_to_matrix(np.array([0.3, 0.2, 1.0]))
    s, r2, t = umeyama(p, 2.5 * p @ r.T + [1, 2, 3])
    assert s == pytest.approx(2.5)
    np.testing.assert_allclose(r2, r, atol=1e-10)
    np.testing.assert_allclose(t, [1, 2, 3], atol=1e-10)


def test_interpolation_passes_through_keys_and_handles_uneven_times():
    t = np.array([0, 1, 2.5, 3, 5, 8.0])
    r = rotvec_to_matrix(np.stack([0 * t, 0.05 * t, 0 * t], 1))
    c = np.stack([t, 2 * t, 0 * t], 1)
    r2, c2 = interpolate_poses(t, r, c, np.array([0, 2.5, 4.0, 8, 99]))
    np.testing.assert_allclose(c2[:, 0], [0, 2.5, 4, 8, 8], atol=1e-9)
    assert rotation_angle_deg(r2[2], rotvec_to_matrix(np.array([0, 0.2, 0]))) < 1e-6
