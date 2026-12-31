"""Moving things, shots and corrections, from footage to export, against what was really filmed."""

import subprocess

import cv2
import numpy as np
import pytest

from studio.ai.models import is_installed
from studio.compositing.matte import MaskFiles, mask_size
from studio.core.transforms import umeyama
from studio.diagnostics.synthetic import CART, object_mask
from studio.jobs.context import JobContext
from studio.jobs.services import JOBS, apply_result
from studio.media.ffmpeg import tool
from studio.motion import move
from studio.scene.stereo import scene_cameras
from studio.schemas import exchange
from studio.storage.project import Project
from studio.tracking.solver import Solve
from tests.fixtures.clips import OUT, clip

needs_models = pytest.mark.skipif(not is_installed("depth-anything-v2-small"), reason="the models are not there: scripts/fetch_models.py")


def do(p, job, q=None):
    r = JOBS[job](p, q or {}, JobContext())
    apply_result(p, r)
    return r


@pytest.fixture(scope="module")
def followed(tmp_path_factory):
    path, sc = clip("walk", 60, 520.0, cart=True)
    p = Project.create(tmp_path_factory.mktemp("move"), "cart")
    do(p, "import_media", {"path": str(path)})
    do(p, "solve")
    x = p.new_layer("Cart")
    f = MaskFiles(p, x.id)
    for i in range(60):
        f.write(i, cv2.resize(object_mask(sc, i, "cart"), mask_size(p.media), interpolation=cv2.INTER_NEAREST), key=i == 30)
    r = do(p, "track_move", {"layer": x.id})
    p.save()
    return p, sc, r["move"]


def to_truth(p, sc):
    s = Solve(p.solve_dir(p.data["active_solve"]))
    a = np.array(p.data["alignment"])
    return umeyama(scene_cameras(s, a)[2], -np.einsum("nji,nj->ni", sc.r_wc, sc.t_wc)), a


@pytest.mark.models
@needs_models
def test_a_sliding_box_is_followed_through_space(followed):
    p, sc, d = followed
    (k, r, _), a = to_truth(p, sc)
    q = move.load(p, d, a)
    way = k * (q["matrix"][:, :3, 3] - q["matrix"][0, :3, 3]) @ r.T
    true = np.zeros((60, 3))
    true[:, 0] = CART / 60 * np.arange(60)
    i = q["frames"]
    off = np.linalg.norm(way - (true[i] - true[i[0]]), axis=1)
    assert np.median(off) < 0.08 and off.max() < 0.2, off.round(3)
    size = np.sort(k * np.ptp(q["body_vertices"], axis=0))
    np.testing.assert_allclose(size, [0.6, 0.7, 0.9], atol=0.13)
    assert d["facts"]["error_px"] < 1.0 and d["layer"]["name"] == "Cart"


@pytest.mark.models
@needs_models
def test_it_is_exported_with_its_own_distance(followed, tmp_path):
    from studio.media.images import read_exr
    p, _, d = followed
    out = tmp_path / "x"
    do(p, "export", {"target": str(out)})
    man, root = exchange.load(str(out))
    m = man["masks"][0]
    assert man["moves"][0]["name"] == "Cart" and m["distance_source"] == "movement"
    z = np.load(out / m["distance_file"])
    e = read_exr(out / m["distance_map"]["pattern"].replace("{frame:06d}", "000031"))["Y"]
    assert abs(np.median(e) / z[30] - 1) < 0.25
    # Again: what has not changed is taken over, not written anew.
    plate = out / man["plate"]["path"]
    if not man["plate"].get("external"):
        when = plate.stat().st_mtime_ns
        do(p, "export", {"target": str(out)})
        assert plate.stat().st_mtime_ns == when


def test_moving_things_from_blender_reach_an_open_project(tmp_path):
    from studio.jobs.remote import adopt_cut_outs
    from studio.storage.files import write_json
    p = Project.create(tmp_path, "a")
    x = p.new_layer("Person")
    write_json(p.mask_dir(x.id) / "layer.json", x.__dict__)
    q = Project.open(p.root)  # the window, which has not heard of it
    q.data["layers"] = []
    assert adopt_cut_outs(q) and q.layers()[0].name == "Person"
    assert not adopt_cut_outs(q)
    q.data["layers"], q.data["dropped_layers"] = [], [x.id]
    assert not adopt_cut_outs(q), "a deleted layer does not come back"


def test_every_shot_gets_its_own_camera(tmp_path):
    from studio.jobs.shots import all_of, cuts_of, main_of
    a, b = clip("walk", 60)[0], clip("orbit", 60)[0]
    path = OUT / "two_shots.mp4"
    if not path.exists():
        (tmp_path / "l.txt").write_text(f"file '{a.as_posix()}'\nfile '{b.as_posix()}'\n")
        subprocess.run([tool("ffmpeg"), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(tmp_path / "l.txt"), "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", str(path)], check=True)
    p = Project.create(tmp_path, "film")
    do(p, "import_media", {"path": str(path)})
    do(p, "solve")
    assert cuts_of(p) == [(0, 59), (60, 119)]
    r = do(p, "track_shots", {"depth": False})["shots"]
    p.save()
    assert len(r["ready"]) == 1 and not r["failed"]
    every = all_of(p)
    assert len(every) == 2
    for d, rng in zip(every, ((0, 59), (60, 119))):
        q = Project.open(d)
        assert q.frame_range == rng and q.data["active_solve"]
        s = Solve(q.solve_dir(q.data["active_solve"]))
        assert (s.status[(s.frames >= rng[0]) & (s.frames <= rng[1])] != 3).all() and s.meta["metrics"]["quality"] in ("good", "usable")
        assert main_of(q).root == p.root
    assert do(p, "export", {"target": str(tmp_path / "e")})["export"]["frames"] == 60
