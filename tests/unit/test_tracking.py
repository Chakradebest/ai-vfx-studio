import cv2
import numpy as np

from studio.calibration.rolling import RowTiming, row_position
from studio.tracking.anchor import Anchors


def test_anchors_remove_drift_through_rotation_zoom_and_light():
    rng = np.random.default_rng(1)
    img = cv2.GaussianBlur(rng.integers(0, 255, (400, 600)).astype(np.float32), (0, 0), 3)
    img = ((img - img.min()) / np.ptp(img) * 200).astype(np.uint8)
    p = rng.uniform([150, 100], [450, 300], (200, 2)).astype(np.float32)
    a = Anchors()
    a.add(img, p)
    for k in range(1, 11):
        m = cv2.getRotationMatrix2D((300, 200), 2.0 * k, 1 + 0.02 * k)
        now = np.clip(cv2.warpAffine(img, m, (600, 400), flags=cv2.INTER_CUBIC) * 0.8 + 20, 0, 255).astype(np.uint8)
        truth = p @ m[:, :2].T + m[:, 2]
        q, fresh = a.correct(now, (truth + rng.normal(0, 0.6, p.shape)).astype(np.float32))  # flow with a new error in every frame
        e = np.linalg.norm(q - truth, axis=1)
        assert np.median(e) < 0.06 and np.percentile(e, 90) < 0.2
    assert not fresh.any()


def test_a_changed_point_gets_a_new_patch():
    rng = np.random.default_rng(2)
    one, two = (cv2.GaussianBlur(rng.integers(0, 255, (100, 100), np.uint8), (0, 0), 2) for _ in range(2))
    p = np.array([[50, 50]], np.float32)
    a = Anchors()
    a.add(one, p)
    fresh = [bool(a.correct(two, p)[1][0]) for _ in range(8)]
    assert fresh.index(True) == 6 and sum(fresh) == 1


def test_rows_follow_the_sensor_when_footage_is_displayed_rotated():
    xy = np.array([[0.0, 0.0]])
    size = {"width": 100, "height": 50}
    assert [float(row_position(xy, {**size, "rotation": r})[0]) for r in (0, 90, 180, 270)] == [-0.5, 0.5, 0.5, -0.5]


def test_row_timing_moves_points_to_the_middle_row():
    info = {"width": 100, "height": 100, "rotation": 0}
    ids, start, v = np.arange(5), np.random.default_rng(3).uniform(20, 80, (5, 2)), np.array([3.0, 0.0])

    def obs(i):  # every point moves 3 px per frame and is seen at its own row's time, readout 0.5
        return ids, (start + v * (i + 0.5 * (start[:, 1:] / 100 - 0.5))).astype(np.float32)

    t = RowTiming(obs, np.arange(10), info)
    t.readout = 0.5
    for i in (0, 4, 9):
        np.testing.assert_allclose(t.at(i)[1], start + v * i, atol=1e-3)
    best, gain = t.estimate(lambda r: 1 + (r - 0.33) ** 2)
    assert abs(best - 0.33) < 1e-6 and gain > 0
