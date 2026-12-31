"""Parts of following things that move, of the light and of people, on numbers whose truth is known."""

import json
from datetime import UTC, datetime

import cv2
import numpy as np
import pytest

from studio.core.transforms import rotvec_to_matrix
from studio.motion import path as paths


def world(n=60, points=80, still=20, noise=0.2):
    """A box that stands, then slides and turns, seen by a moving camera."""
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (points, 3)) * [0.5, 0.3, 0.3]
    s = np.clip((np.arange(n) - still) / (n - still), 0, 1)
    s = s * s * (3 - 2 * s)
    r = rotvec_to_matrix(np.stack([0 * s, 0 * s, 1.1 * s], 1))
    t = np.stack([2.0 * s, 0.4 * np.sin(2 * s), 0.3 + 0 * s], 1)
    eye = np.stack([-1 + 2 * np.arange(n) / n, np.full(n, -4.0), 1.6 + 0.05 * np.sin(np.arange(n) / 5)], 1)
    rc = np.tile(np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), (n, 1, 1)) @ np.eye(3)
    tc = -np.einsum("nij,nj->ni", rc, eye)
    f, p = np.repeat(np.arange(n), points), np.tile(np.arange(points), n)
    q = np.einsum("nij,nj->ni", rc[f], np.einsum("nij,nj->ni", r[f], x[p]) + t[f]) + tc[f]
    uv = q[:, :2] / q[:, 2:] + rng.normal(0, noise / 1000, (len(q), 2))
    return paths.Shot(rc, tc, np.full(n, 1000.0), f, p, uv), paths.Path(r, t, x)


def test_a_disturbed_path_comes_back():
    s, true = world()
    rng = np.random.default_rng(1)
    bad = paths.Path(rotvec_to_matrix(rng.normal(0, 0.03, (60, 3))) @ true.r, true.t + rng.normal(0, 0.03, (60, 3)), true.x + rng.normal(0, 0.02, true.x.shape))
    p = paths.refine(s, bad, paths.Rules(pixel=0.3), 25)
    assert np.median(paths.errors(s, p)) < 0.4
    k = np.median(np.linalg.norm(p.t - s.eye, axis=1) / np.linalg.norm(true.t - s.eye, axis=1))  # the size is free
    p = paths.rescale(s, p, 1 / k)
    turn = np.degrees(np.linalg.norm(paths.rotvec(p.r @ p.r[0].T @ (true.r @ true.r[0].T).transpose(0, 2, 1)), axis=1))
    moved = (p.t - p.t[0]) - (true.t - true.t[0])
    assert turn.max() < 1.5 and np.linalg.norm(moved, axis=1).max() < 0.08


def test_standing_still_is_recognized_and_becomes_exact():
    s, true = world(still=25)
    a, b = paths.still(s, true)[0]
    assert a == 0 and 22 <= b <= 34
    p = paths.rest(s, true)
    assert np.ptp(p.t[:b + 1], axis=0).max() < 1e-12
    assert np.linalg.norm(p.t[-1] - true.t[-1]) < 1e-9


def test_the_wrong_size_shows_in_a_shaky_path():
    s, true = world()
    k, unsure = paths.steady(s, paths.rescale(s, true, 1.3))
    assert abs(k * 1.3 - 1) < 0.12 and unsure < 0.5


def test_a_body_is_a_box_where_the_object_is_one():
    from studio.motion.shape import body
    rng = np.random.default_rng(0)
    p = rng.uniform(-0.5, 0.5, (6000, 3))
    side = rng.integers(0, 2, 6000)
    p[side == 0, 1] = -0.5
    p[side == 1, 2] = 0.5
    b = body(p * [1.2, 0.8, 0.6], np.array([0, 0, 1.0]), -0.5)
    assert b["kind"] == "box"
    np.testing.assert_allclose(np.sort(b["hi"] - b["lo"]), np.sort([1.2, 0.8, 0.8]), atol=0.03)  # down to where it stands
    ball = rng.normal(size=(4000, 3))
    assert body(ball / np.linalg.norm(ball, axis=1, keepdims=True), np.array([0, 0, 1.0]), -1)["kind"] == "hull"


def test_the_sun_is_where_an_almanac_says():
    from studio.calibration.autodetect import sun_at
    # Greenwich, noon at the summer solstice of 2024: 62 degrees high, due south.
    d = sun_at(51.48, 0.0, datetime(2024, 6, 21, 12, 2, tzinfo=UTC))
    assert abs(np.degrees(np.arcsin(d[2])) - 61.96) < 0.1 and abs(np.degrees(np.arctan2(d[0], -d[1]))) < 0.5
    d = sun_at(0.0, 0.0, datetime(2024, 3, 20, 18, 0, tzinfo=UTC))  # equinox on the equator: sunset due west
    assert abs(d[2]) < 0.04 and d[0] < -0.99


def test_light_is_found_from_shadows():
    from studio.scene.light import estimate
    g = 0.05
    x, y = np.meshgrid(np.arange(-3, 3, g), np.arange(-3, 3, g))
    h = np.where((np.abs(x) < 0.4) & (np.abs(y) < 0.4), 1.2, 0.0)  # a block on a plain
    n = x.shape[0]
    v = np.stack([x, y, h], -1).reshape(-1, 3).astype(np.float32)
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    f = np.concatenate([np.stack([i, i + 1, i + n + 1], 1), np.stack([i, i + n + 1, i + n], 1)]).astype(np.int32)
    to = np.array([0.6, 0.35, 0.72])
    to /= np.linalg.norm(to)
    dark = np.zeros(len(v), bool)
    for k in np.arange(0.02, 1.7, 0.02):  # march every ground point to the sun
        q = v + k * to
        dark |= (h.ravel() == 0) & (np.abs(q[:, 0]) < 0.4) & (np.abs(q[:, 1]) < 0.4) & (q[:, 2] < 1.2)
    rng = np.random.default_rng(0)
    rgb = np.clip(np.where(dark[:, None], [92, 98, 112], [168, 164, 158]) + rng.normal(0, 5, (len(v), 3)), 0, 255).astype(np.uint8)
    meta = {"voxel": g, "objects": [{"index": 0, "kind": "road"}]}
    r = estimate({"vertices": v, "faces": f, "owner": np.zeros(len(f), int), "rgb": rgb}, meta)
    assert r["kind"] == "sun" and np.degrees(np.arccos(np.array(r["to_sun"]) @ to)) < 8, r
    assert r["ratio"][0] > r["ratio"][2] > 1.8, "the sun is warmer than the sky"


def test_a_low_sun_is_not_stronger_than_the_air_allows():
    from studio.scene.light import _clear_sky
    assert _clear_sky(np.sin(np.radians(13))) < 3.5 < _clear_sky(np.sin(np.radians(45))) < 9


class Camera:
    """Looks level from 1.6 m at a figure that walks by."""

    class K:
        width, height, fx, fy, cx, cy = 1280, 720, 900.0, 900.0, 640.0, 360.0

        def pixel_to_normalized(self, uv):
            return (np.asarray(uv, float) - [self.cx, self.cy]) / self.fx

        def undistort_normalized(self, n):
            return n

    def __init__(self, n):
        self.meta = {"kind": "free", "zoom": False}
        self.frames = np.arange(n)
        self.status = np.zeros(n, int)
        self.r = np.tile(np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), (n, 1, 1))
        self.centers = np.stack([np.zeros(n), np.full(n, -5.0), np.full(n, 1.6)], 1)
        self.t = -np.einsum("nij,nj->ni", self.r, self.centers)

    def index(self, f):
        return f

    def intrinsics(self, i):
        return self.K()


def test_people_stand_where_their_feet_are():
    from studio.motion.person import stand
    n = 40
    cam = Camera(n)
    x = np.linspace(-1.2, 1.2, n)

    def mask(f):
        m = np.zeros((720, 1280), np.uint8)
        px = lambda a, z: (int(900 * a / 5 + 640), int(900 * (1.6 - z) / 5 + 360))  # noqa: E731
        cv2.rectangle(m, px(x[f] - 0.25, 1.75), px(x[f] + 0.25, 0.8), 255, -1)
        cv2.rectangle(m, px(x[f] - 0.15, 0.8), px(x[f] + 0.15, 0.0), 255, -1)
        return m

    d = stand({"width": 1280, "height": 720}, cam, np.eye(4), np.arange(n), mask, lambda q: np.zeros(len(q)))
    assert abs(d["tall"] - 1.75) < 0.05
    np.testing.assert_allclose(d["foot"][5:-5, 0], x[5:-5], atol=0.06)
    assert np.abs(d["foot"][:, 1]).max() < 0.15
    assert d["half"][1, 1] > 1.4 * d["half"][-1, 1], "shoulders are wider than feet"
    assert stand({"width": 1280, "height": 720}, cam, np.eye(4), np.arange(n), mask, None) is None


def test_every_kind_has_its_own_color():
    from studio.scene.build import COLORS, color_of
    channel = lambda c: [int(c[i:i + 2], 16) for i in (1, 3, 5)]  # noqa: E731
    r, g, b = channel(color_of("building"))
    assert b > r and b > g
    r, g, b = channel(color_of("tree"))
    assert g > 1.5 * r and g > 1.5 * b
    r, g, b = channel(color_of("car"))
    assert r > 3 * g and r > 3 * b
    assert color_of("floor") == color_of("road") and channel(color_of("floor"))[0] > 200 > channel(color_of("floor"))[1] > channel(color_of("floor"))[2]
    others = [color_of(k) for k in ("skateboard", "umbrella", "kite", "robot", "piano")]
    assert len(set(others)) == 5 and not set(others) & set(COLORS.values())


def test_the_addon_in_blender_is_brought_up_to_date(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    from studio.export import blender
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import build_addon
    z = build_addon.build(tmp_path / "z")
    monkeypatch.setattr(blender, "addon_zip", lambda: z)
    old, never = tmp_path / "5.0", tmp_path / "4.2"
    have = old / "extensions/user_default/vfx_tracking_studio"
    have.mkdir(parents=True)
    never.mkdir()
    (have / "blender_manifest.toml").write_text('id = "vfx_tracking_studio"\nversion = "0.3.0"\n')
    (have / "gone.py").write_text("")
    v = blender.update_addon([old, never])
    assert v and f'version = "{v}"' in (have / "blender_manifest.toml").read_text()
    assert (have / "physics.py").exists() and not (have / "gone.py").exists()
    assert not (never / "extensions").exists(), "it is only updated where the user installed it"
    assert blender.update_addon([old, never]) is None


def test_jobs_for_blender_are_limited_and_reported(tmp_path, monkeypatch):
    from studio.jobs import once
    monkeypatch.setenv("VFX_STUDIO_HOME", str(tmp_path / "h"))
    s = tmp_path / "s.jsonl"
    assert once.main(["x", "--job", "benchmark", "--project", str(tmp_path), "--params", "{}", "--status", str(s)]) == 1
    last = json.loads(s.read_text(encoding="utf-8").splitlines()[-1])
    assert last["type"] == "error" and "only be started in the studio" in last["message"]


def test_a_project_that_is_open_is_not_changed_from_blender(tmp_path, monkeypatch):
    import os

    from studio.jobs import once
    from studio.storage.project import Project
    monkeypatch.setenv("VFX_STUDIO_HOME", str(tmp_path / "h"))
    p = Project.create(tmp_path, "a")
    (p.root / ".open").write_text(str(os.getpid()))
    s = tmp_path / "s.jsonl"
    assert once.main(["x", "--job", "set_place", "--project", str(p.root), "--params", "{}", "--status", str(s)]) == 1
    assert "is open in VFX Studio" in s.read_text(encoding="utf-8")
    (p.root / ".open").write_text("not a number")
    assert not once.opened_by(p.root)


@pytest.mark.parametrize("kind,now,same", [("pavement", "floor", True), ("wall", "building", True), ("tree", "building", False)])
def test_a_closer_look_does_not_rename_the_ground(kind, now, same):
    from studio.scene.correct import same_ground
    a = {"vertices": np.zeros((9, 3)), "faces": np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]]), "owner": np.array([0, 0, 1])}
    meta = {"objects": [{"index": 0, "kind": now}, {"index": 1, "kind": "car"}]}
    assert same_ground(a, meta, np.arange(3), kind) is same
