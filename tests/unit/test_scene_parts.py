"""Single steps of the scene model, on scenes small enough to know the answer."""

import numpy as np
import pytest

from studio.compositing.occlusion import distance_map
from studio.core.camera import Intrinsics
from studio.scene import objects as ob
from studio.scene.stereo import H, View, W

G = ob.GROUPS.index
N = 200  # side of the test ground


def test_points_far_outside_do_not_fold_back_into_the_picture():
    k = Intrinsics(3840, 2160, 3050, 3050, 1920, 1080, k1=-0.002, k2=-0.0013)
    near, far = np.array([[0.3, 0.1, 1.0]]), np.array([[5.2, 0.1, 1.0]])
    assert np.isfinite(k.project_camera(near)).all()
    assert np.isnan(k.project_camera(far)).all()
    from dataclasses import replace
    assert np.isfinite(replace(k, k1=0.02, k2=0.0).project_camera(far)).all()  # this formula never turns back


def test_every_pixel_of_a_deep_object_has_its_own_distance():
    k = Intrinsics(960, 540, 700, 700, 480, 270)
    u, v = np.meshgrid(np.linspace(0, 1, 120), np.linspace(-3, 3, 60))
    wall = np.stack([-6 + 12 * u, v, 20 + 15 * u], -1).reshape(-1, 3)  # recedes from 20 to 35
    back = wall + [0, 0, 12]  # its far side, which must not shine through
    z = distance_map(np.concatenate([wall, back]), np.eye(3), np.zeros(3), k, 0.12, (480, 270))
    for u in (0.1, 0.5, 0.9):
        p = np.array([-6 + 12 * u, 0, 20 + 15 * u])
        x = int((700 * p[0] / p[2] + 480) / 2)
        assert z[135, x] == pytest.approx(p[2], rel=0.03)
    assert distance_map(wall - [0, 0, 100], np.eye(3), np.zeros(3), k, 0.12, (480, 270)) is None


def road_views(n=6):
    """Cameras side by side looking at a flat wall 10 away."""
    k = np.array([[900, 0, W / 2], [0, 900, H / 2], [0, 0, 1.0]])
    out = []
    for i in range(n):
        v = View(i, k, np.eye(3), np.array([-0.4 * i, 0, 0.0]), np.full((H, W, 3), 90, np.uint8), np.full((H, W), 10, np.float32), np.ones((H, W), bool))
        out.append(v)
    return out


def test_what_moves_is_left_out_and_what_is_parked_stays():
    views, shares = road_views(), []
    for i, v in enumerate(views):
        s = np.zeros((len(ob.GROUPS), ob.LH, ob.LW), np.float16)
        s[G("road")] = 1
        for x in (0.5, -2.5 + 1.1 * i):  # the first car is parked, the second one drives
            uv, _ = v.project(np.array([[x - 0.3, 1.0, 10], [x + 0.3, 1.4, 10]], np.float32))
            a, b = (uv * [ob.LW / W, ob.LH / H]).astype(int)
            s[:, a[1]:b[1], a[0]:b[0]] = 0
            s[G("car"), a[1]:b[1], a[0]:b[0]] = 1
        shares.append(s)
    assert ob.find_passing(views, shares) >= 5
    for i, v in enumerate(views):
        parked, driving = v.project(np.array([[0.5, 1.2, 10], [-2.5 + 1.1 * i, 1.2, 10]], np.float32))[0].astype(int)
        assert not v.passing[parked[1], parked[0]]
        if abs(-2.5 + 1.1 * i - 0.5) > 1:
            assert v.passing[driving[1], driving[0]]
            j = ob.see(v, np.array([[-2.5 + 1.1 * i, 1.2, 10]], np.float32))[0]
            assert len(j) == 0, "what is behind a passing car is not seen"


def patch(kind, n=N):
    """A square of one kind with an island in the middle, as votes on a grid."""
    y, x = np.mgrid[:n, :n]
    vert = np.stack([x.ravel(), y.ravel(), np.zeros(n * n)], 1).astype(np.float32) * 0.5
    i = np.arange(n * n).reshape(n, n)
    edges = np.concatenate([np.stack([i[:, :-1].ravel(), i[:, 1:].ravel()], 1), np.stack([i[:-1].ravel(), i[1:].ravel()], 1)])
    votes = np.zeros((n * n, len(ob.GROUPS)), np.float32)
    votes[:, G(kind)] = 1
    inside = ((abs(x - N // 2) < 9) & (abs(y - N // 2) < 9)).ravel()
    return vert, edges, votes, inside


@pytest.mark.parametrize("around,island", [("tree", "building"), ("building", "tree"), ("road", "tree")])
def test_an_island_keeps_its_name_when_the_pictures_are_sure(around, island):
    for sure in (True, False):
        vert, edges, votes, inside = patch(around)
        votes[inside] = 0
        votes[inside, G(island)] = 0.8 if sure else 0.53
        votes[inside, G(around)] = 0.2 if sure else 0.47
        things = ob.separate(vert, edges, votes, np.full(len(vert), 0.25, np.float32), 0.5, [], [])
        mid = N // 2 * N + N // 2
        assert next(t.kind for t in things if mid in t.verts) == (island if sure else around)


def test_a_flat_roof_is_not_a_road():
    vert, edges, votes, inside = patch("road")
    rim = ((np.abs(vert[:, :2] - N / 4) < 5.6).all(1)) & ~inside
    votes[rim] = 0
    votes[rim, G("building")] = 1
    vert[inside | rim, 2] = 12
    lab = ob._roofs(vert, edges, votes.argmax(1), np.full(len(vert), 0.25), 0.5)
    assert (lab[inside] == G("building")).all() and (lab[~inside & ~rim] == G("road")).all()
    vert[:, 2] = 0  # the same pattern on the ground is a courtyard
    lab = ob._roofs(vert, edges, votes.argmax(1), np.full(len(vert), 0.25), 0.5)
    assert (lab[inside] == G("road")).all()
