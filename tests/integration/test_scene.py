"""The scene model, checked against the room it was filmed in."""

import numpy as np
import pytest

from studio.ai.models import is_installed
from studio.jobs.context import JobContext
from studio.jobs.services import JOBS, apply_result
from studio.schemas import exchange
from studio.storage.project import Project
from tests.fixtures.clips import clip

pytestmark = [pytest.mark.models, pytest.mark.skipif(not is_installed("depth-anything-v2-small"), reason="the models are not there: scripts/fetch_models.py")]


def do(p, job, q=None):
    r = JOBS[job](p, q or {}, JobContext())
    apply_result(p, r)
    return r


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    path, sc = clip("walk", 60)
    p = Project.create(tmp_path_factory.mktemp("scene"), "room")
    do(p, "import_media", {"path": str(path)})
    do(p, "solve")
    do(p, "build_scene", {"preset": "preview", "views": 9})
    return p, sc


def test_the_surface_is_where_the_room_is(built):
    from studio.core.transforms import umeyama
    from studio.scene.build import load
    from studio.tracking.solver import Solve
    p, sc = built
    a, meta = load(p.path(p.data["model"]["active"]), np.array(p.data["alignment"]))
    s = Solve(p.solve_dir(p.data["active_solve"]))
    m = np.array(p.data["alignment"])
    eyes = s.centers @ m[:3, :3].T + m[:3, 3]
    k, r, t = umeyama(eyes, -np.einsum("nji,nj->ni", sc.r_wc, sc.t_wc))
    real = np.isin(a["owner"], [e["index"] for e in meta["objects"] if not e.get("guessed")])
    v = k * a["vertices"][np.unique(a["faces"][real])] @ r.T + t
    off = np.full(len(v), np.inf)
    for q in sc.quads:  # distance to the nearest of the true surfaces
        u, w = q.u, q.v
        n = np.cross(u, w)
        n = n / np.linalg.norm(n)
        d = v - q.o
        x, y = d @ u / (u @ u), d @ w / (w @ w)
        inside = (x > -0.02) & (x < 1.02) & (y > -0.02) & (y < 1.02)
        off = np.where(inside, np.minimum(off, np.abs(d @ n)), off)
    assert meta["measured"] > 0.5 and len(v) > 5000
    assert np.median(off) < 0.03 and (off < 0.12).mean() > 0.85, (np.median(off), (off < 0.12).mean())
    assert a["still"].max() < len(meta["views"]) and (a["still"][real] >= 0).mean() > 0.8


def test_the_model_follows_when_the_scene_is_scaled(built):
    from studio.scene.build import load
    p, _ = built
    m = np.array(p.data["alignment"])
    f = p.path(p.data["model"]["active"])
    a, da = load(f, m)
    b, db = load(f, np.diag([3.0, 3, 3, 1]) @ m)
    np.testing.assert_allclose(b["vertices"], 3 * a["vertices"], rtol=1e-4, atol=1e-4)
    big = max(range(len(da["objects"])), key=lambda i: da["objects"][i]["area"])
    np.testing.assert_allclose(db["objects"][big]["size"], 3 * np.array(da["objects"][big]["size"]), rtol=1e-3)


def test_it_is_exported_and_hidden_objects_stay_behind(built, tmp_path):
    from studio.storage.files import read_json, write_json
    p, _ = built
    f = p.path(p.data["model"]["active"], "objects.json")
    meta = read_json(f)
    n = len(meta["objects"])
    meta["objects"][0]["hidden"] = True
    write_json(f, meta)
    assert "model" in p.data["export"]["include"]
    r = do(p, "export", {"target": str(tmp_path / "o")})["export"]
    man, root = exchange.load(str(tmp_path / "o"))
    assert r["model"] == man["model"]["count"] == n - 1
    with np.load(tmp_path / "o" / man["model"]["file"]) as z:
        assert meta["objects"][0]["index"] not in z["owner"] and len(z["faces"]) == man["model"]["faces"]
    assert len(list((tmp_path / "o" / man["model"]["stills"]).glob("*.jpg"))) == len(meta["views"])
    meta["objects"][0]["hidden"] = False
    write_json(f, meta)


def test_objects_become_masks_and_can_be_joined(built):
    from studio.scene.build import load, merge
    from studio.scene.objects import SPREAD
    p, _ = built
    f = p.path(p.data["model"]["active"])
    _, meta = load(f)
    es = [e for e in meta["objects"] if not e.get("guessed")]
    e = next((e for e in es if e["kind"] not in SPREAD), es[0])
    x = p.new_layer(e["name"])
    p.save()
    r = do(p, "mask_object", {"object": e["id"], "layer": x.id})["preview"]
    from studio.media.images import read_gray
    assert 0 <= r["frame"] < 60 and (read_gray(r["path"]) > 0).mean() > 0.001
    if len(es) > 1:
        merge(f, [es[0]["id"], es[1]["id"]])
        a, after = load(f)
        assert len(after["objects"]) == len(meta["objects"]) - 1
        assert set(np.unique(a["owner"])) <= {q["index"] for q in after["objects"]}


def test_a_plain_object_gets_its_distance_from_the_model(built):
    import cv2

    from studio.compositing.matte import MaskFiles, mask_size
    from studio.compositing.occlusion import layer_distance, surface_points
    from studio.diagnostics.synthetic import object_mask
    from studio.export.exporter import _model_surface
    from studio.tracking.solver import Solve
    p, sc = built
    s = Solve(p.solve_dir(p.data["active_solve"]))
    x = p.new_layer("Wall")
    f = MaskFiles(p, x.id)
    for n in range(0, 60, 10):
        f.write(n, cv2.resize(object_mask(sc, n, "wall"), mask_size(p.media), interpolation=cv2.INTER_NEAREST))
    nothing = np.zeros(0, int)
    assert layer_distance(s, nothing, x) is None
    d = layer_distance(s, nothing, x, surface_points(s, f, x, p.media, _model_surface(p, np.array(p.data["alignment"]))[0]))
    from studio.compositing.occlusion import layer_points
    tracked = layer_distance(s, layer_points(s, f, x, p.media), x)
    assert d["source"] == "scene model" and tracked["source"] == "points"
    np.testing.assert_allclose(d["distance"], tracked["distance"], rtol=0.06)
