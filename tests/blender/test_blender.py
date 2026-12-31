"""Imports a real export in every Blender found and renders the occlusion scene."""

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from studio.compositing.matte import MaskFiles, mask_size
from studio.diagnostics.synthetic import object_mask, render
from studio.jobs.context import JobContext
from studio.jobs.services import JOBS, apply_result
from studio.media.images import read_image
from studio.storage.project import Project
from tests.fixtures.clips import clip

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
TOLERANCE_PX = 0.05


def blenders() -> list[Path]:
    env = os.environ.get("VFX_STUDIO_BLENDER")
    if env:
        return [Path(p) for p in env.split(os.pathsep)]
    c = sorted(Path("C:/Program Files/Blender Foundation").glob("*/blender.exe")) + sorted(Path("C:/").glob("blender*/blender.exe")) if sys.platform == "win32" else []
    return [p for p in c if p.exists()]


pytestmark = [pytest.mark.blender, pytest.mark.skipif(not blenders(), reason="Blender was not found")]


@pytest.fixture(scope="module", params=["plain", "distorted"])
def export(request, tmp_path_factory):
    import build_addon
    build_addon.sync_schema()
    path, sc = clip("walk", 60) if request.param == "plain" else clip("orbit", 60, 1300.0, k1=-0.12)
    p = Project.create(tmp_path_factory.mktemp("bl"), request.param)
    x = None
    for job in ("import_media", "solve", "mask", "mask_propagate", "export"):
        if job == "mask":
            x = p.new_layer("Wall")
            MaskFiles(p, x.id).write(30, cv2.resize(object_mask(sc, 30, "wall"), mask_size(p.media), interpolation=cv2.INTER_NEAREST), key=True)
            continue
        q = {"import_media": {"path": str(path)}, "mask_propagate": {"layer": x.id if x else "", "engine": "classic"}}.get(job, {})
        apply_result(p, JOBS[job](p, q, JobContext()))
    return p.path("exports", "blender"), sc, request.param


@pytest.mark.parametrize("exe", blenders(), ids=lambda p: p.parent.name)
def test_import_and_render(export, exe, tmp_path):
    folder, sc, kind = export
    out = tmp_path / "r.json"
    subprocess.run([str(exe), "-b", "--factory-startup", "--python-exit-code", "3", "--python", str(ROOT / "tests/blender/run_import.py"), "--",
                    str(ROOT / "blender_addon"), str(folder / "scene.json"), str(out), str(tmp_path)], check=True, capture_output=True, timeout=110)
    r = json.loads(out.read_text())
    assert r["ok"], r.get("error")
    assert r["verify"]["max"] < TOLERANCE_PX and r["verify"]["points"] > 200
    assert r["before"] == r["after"] and r["nodes"][0] == r["nodes"][1] and r["kept_user_object"]
    assert r["fps"] == pytest.approx(30) and r["range"] == [1, 60]
    a = r["areas"]
    assert r["sheet_hidden"], "the stand-in for a masked object cuts objects in the 3D view"
    assert r["distances"] and r["depth_nodes"][0] is False
    assert a["front"] > 0.97 * a["front_no_mask"], "an object in front of the wall must stay visible"
    assert 0.02 * a["behind_no_mask"] < a["behind"] < 0.75 * a["behind_no_mask"], "an object behind the wall must be partly hidden"
    # What must remain visible follows from ground truth: the unhidden object minus the true wall.
    maps = sc.k.undistort_map() if kind == "distorted" else None
    is_green = lambda n: (lambda i: (i[..., 1] > 150) & (i[..., 0] < 90) & (i[..., 2] < 90))(read_image(tmp_path / n))  # noqa: E731
    whole, seen = is_green("behind_open.png"), is_green("behind.png")
    wall = object_mask(sc, r["plate_frames"][1] - 1, "wall")
    wall = cv2.remap(wall, *maps, cv2.INTER_LINEAR) if maps else wall
    wall = cv2.resize(wall, whole.shape[::-1], interpolation=cv2.INTER_AREA) > 127
    wrong = ((whole & ~wall) ^ seen).sum() / whole.sum()
    assert wrong < 0.05, f"{wrong:.1%} of the object is hidden or shown wrongly"
    assert abs(a["behind"] - a["behind_geometry"]) < 0.06 * whole.sum(), "mask and flat occluder must roughly agree"
    # The rendered background is the right frame, undistorted when the lens was.
    for f in r["plate_frames"]:
        got = read_image(tmp_path / f"plate_{f:06d}.png").astype(float)
        d = []
        for k in (-1, 0, 1):
            i = f - 1 + k
            if 0 <= i < 60:
                img = render(sc, i, False)[0]
                img = cv2.remap(img, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) if maps else img
                d.append((np.abs(cv2.resize(img, got.shape[1::-1], interpolation=cv2.INTER_AREA) - got).mean(), k))
        assert min(d)[1] == 0 and min(d)[0] < 6, (f, d)
    log = ROOT / "tests" / "_out" / "blender.jsonl"
    with open(log, "a") as h:
        h.write(json.dumps({"blender": r["version"], "clip": kind, **r["verify"], "wrong_fraction": float(wrong), "areas": a}) + "\n")


COLORS = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1), (1, 0, 1)]
PLACES = ("floor", "floor", "back", "wall", "crate_front", "crate_side")


@pytest.mark.parametrize("exe", blenders(), ids=lambda p: p.parent.name)
def test_still_objects_stay_locked_to_the_footage(export, exe, tmp_path):
    """The promise of the whole program. Markers are put on real surfaces by clicking and must stay there in the finished pictures."""
    folder, sc, kind = export
    key, frames = 30, list(range(0, 60, 6)) + [59]
    man = json.loads((folder / "scene.json").read_text())
    c = man["camera"]
    size = (c["width"], c["height"])
    maps = sc.k.undistort_map() if kind == "distorted" else None
    # Spots in the middle of named surfaces, so that what is really under every click is known.
    _, depth, which = render(sc, key, False)
    names, clicks, rng = [q.name for q in sc.quads], [], np.random.default_rng(3)
    if maps:
        which = cv2.remap(which.astype(np.float32), *maps, cv2.INTER_NEAREST, borderValue=-1).astype(int)
    for name in PLACES:
        m = (which == names.index(name)).astype(np.uint8)
        m[:40], m[-40:], m[:, :60], m[:, -60:] = 0, 0, 0, 0
        for u, v in clicks:
            cv2.circle(m, (int(u), int(v)), 90, 0, -1)
        inside = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        ys, xs = np.nonzero(inside >= max(3.0, 0.7 * inside.max()))
        if not len(xs):  # this surface is not in the shot
            continue
        k = rng.integers(len(xs))
        clicks.append((float(xs[k]) + 0.5, float(ys[k]) + 0.5))
    truth = []
    for u, v in clicks:
        d = cv2.remap(depth.astype(np.float32), *maps, cv2.INTER_NEAREST) if maps else depth
        z = float(d[int(v), int(u)])
        k = sc.k
        n = np.array([(u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0])
        truth.append(sc.r_wc[key].T @ (n * z - sc.t_wc[key]))
    (tmp_path / "ask.json").write_text(json.dumps({"frame": key + 1, "clicks": clicks, "colors": COLORS, "frames": [i + 1 for i in frames]}))
    subprocess.run([str(exe), "-b", "--factory-startup", "--python-exit-code", "3", "--python", str(ROOT / "tests/blender/run_lock.py"), "--",
                    str(ROOT / "blender_addon"), str(folder / "scene.json"), str(tmp_path / "ask.json"), str(tmp_path)], check=True, capture_output=True, timeout=500)
    r = json.loads((tmp_path / "lock.json").read_text())
    assert r["ok"], r.get("error")
    assert r["placed"] in ("floor", "surface") and r["shadow_floors"] == 1 and 0.004 < r["size"] < 0.46
    if r["placed"] == "floor":
        assert abs(r["foot"]) < 1e-4, "an object placed on the floor must touch it"
    if kind == "plain":
        assert r["kinds"][:2] == ["floor", "floor"] and "surface" in r["kinds"]
    err = []
    for i in frames:
        img = read_image(tmp_path / f"lock_{i + 1:06d}.png").astype(float) / 255
        _, d, _ = render(sc, i, False)
        for j, (p, col) in enumerate(zip(truth, COLORS)):
            q = sc.r_wc[i] @ p + sc.t_wc[i]
            u, v = sc.k.fx * q[0] / q[2] + sc.k.cx, sc.k.fy * q[1] / q[2] + sc.k.cy
            if not (30 < u < size[0] - 30 and 30 < v < size[1] - 30):
                continue
            a, b = int(u), int(v)
            box = img[b - 22:b + 23, a - 22:a + 23]
            m = np.clip(1 - np.abs(box - col).max(2) * 2.5, 0, 1)
            m[m < 0.5] = 0
            if m.sum() < 12:
                continue
            y, x = np.mgrid[0:45, 0:45] + 0.5
            err.append((i, j, float(np.hypot((m * x).sum() / m.sum() + a - 22 - u, (m * y).sum() / m.sum() + b - 22 - v))))
    e = np.array(err)
    with open(ROOT / "tests" / "_out" / "lock.jsonl", "a") as h:
        h.write(json.dumps({"blender": exe.parent.name, "clip": kind, "on": [names[which[int(v), int(u)]] for u, v in clicks], "kinds": r["kinds"], "measured": len(e), "median_px": round(float(np.median(e[:, 2])), 3),
                            "worst_px": round(float(e[:, 2].max()), 3), "by_marker": [round(float(e[e[:, 1] == j, 2].max()), 2) if (e[:, 1] == j).any() else None for j in range(6)]}) + "\n")
    assert len(e) >= 7 * len(clicks), "markers must be found in most pictures"
    assert np.median(e[:, 2]) < 0.6 and e[:, 2].max() < 2.0, e[e[:, 2] > 1.5]


@pytest.fixture(scope="module")
def modelled(tmp_path_factory):
    from studio.ai.models import is_installed
    if not is_installed("depth-anything-v2-small"):
        pytest.skip("the models are not there: scripts/fetch_models.py")
    import build_addon
    build_addon.sync_schema()
    p = Project.create(tmp_path_factory.mktemp("bm"), "model")
    p.data["export"]["include"] = ["camera", "points", "model"]
    for job, q in (("import_media", {"path": str(clip("walk", 60)[0])}), ("solve", {}), ("build_scene", {"preset": "preview", "views": 9}), ("export", {})):
        apply_result(p, JOBS[job](p, q, JobContext()))
    return p.path("exports", "blender")


@pytest.mark.parametrize("exe", blenders(), ids=lambda p: p.parent.name)
def test_the_reconstructed_scene_arrives_in_place(modelled, exe, tmp_path):
    out = tmp_path / "m.json"
    subprocess.run([str(exe), "-b", "--factory-startup", "--python", str(ROOT / "tests/blender/run_model.py"), "--", str(ROOT / "blender_addon"), str(modelled / "scene.json"), str(out)],
                   check=True, capture_output=True, timeout=300)
    r = json.loads(out.read_text())
    assert r["ok"], r.get("error")
    man = json.loads((modelled / "scene.json").read_text())
    desc = json.loads((modelled / man["model"]["objects"]).read_text(encoding="utf-8"))["objects"]
    with np.load(modelled / man["model"]["file"]) as z:
        v, f, owner = z["vertices"], z["faces"], z["owner"]
    assert r["automatic"] == 0 and len(r["objects"]) == len(desc) == man["model"]["count"]
    assert sum(o[2] for o in r["objects"].values()) == len(f), "every triangle arrives"
    for e in desc:
        lo, hi, n, _ = r["objects"][e["name"]]
        p = v[np.unique(f[owner == e["index"]])]
        np.testing.assert_allclose([lo, hi], [p.min(0), p.max(0)], atol=1e-3)
        assert n == (owner == e["index"]).sum()
    assert r["images"] > 0 and r["again"] and r["kept_name"] and r["holdout"] and r["shadows"] and r["off"]
    assert r["placed"] == "model" and r["gap"] < 0.25


@pytest.mark.parametrize("exe", blenders(), ids=lambda p: p.parent.name)
def test_extension_package_is_valid(exe, tmp_path):
    import build_addon
    z = build_addon.build(tmp_path)
    r = subprocess.run([str(exe), "--command", "extension", "validate", str(z)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("exe", blenders(), ids=lambda p: p.parent.name)
def test_bad_scene_gives_a_clear_error(exe, tmp_path):
    (tmp_path / "scene.json").write_text('{"schema": "vfx-tracking-studio/scene", "schema_version": "7.0"}')
    code = (f"import sys,bpy;sys.path.insert(0,{str(ROOT / 'blender_addon')!r});import vfx_tracking_studio as a;a.register()\n"
            f"try:\n bpy.ops.vfxts.import_project(filepath={str(tmp_path / 'scene.json')!r})\nexcept RuntimeError as e: print('GOT',e)")
    r = subprocess.run([str(exe), "-b", "--factory-startup", "--python-expr", code], capture_output=True, text=True, timeout=60)
    assert "Update the add-on" in r.stdout


@pytest.fixture(scope="module")
def moving(tmp_path_factory):
    """The room with a box that slides over the floor, followed and exported with the reconstructed scene."""
    from studio.ai.models import is_installed
    if not is_installed("depth-anything-v2-small"):
        pytest.skip("the models are not there: scripts/fetch_models.py")
    import build_addon
    build_addon.sync_schema()
    path, sc = clip("walk", 60, 520.0, cart=True)
    p = Project.create(tmp_path_factory.mktemp("bt"), "cart")
    for job, q in (("import_media", {"path": str(path)}), ("solve", {})):
        apply_result(p, JOBS[job](p, q, JobContext()))
    x = p.new_layer("Cart")
    for i in range(60):
        MaskFiles(p, x.id).write(i, cv2.resize(object_mask(sc, i, "cart"), mask_size(p.media), interpolation=cv2.INTER_NEAREST), key=i == 30)
    for job, q in (("track_move", {"layer": x.id}), ("build_scene", {"preset": "preview", "views": 9}), ("export", {})):
        apply_result(p, JOBS[job](p, q, JobContext()))
    return p.path("exports", "blender")


@pytest.mark.parametrize("exe", blenders(), ids=lambda p: p.parent.name)
def test_real_and_added_things_live_in_one_world(moving, exe, tmp_path):
    out = tmp_path / "t.json"
    done = subprocess.run([str(exe), "-b", "--factory-startup", "--python", str(ROOT / "tests/blender/run_tools.py"), "--", str(ROOT / "blender_addon"), str(moving / "scene.json"), str(out), str(tmp_path)],
                          capture_output=True, text=True, errors="replace", timeout=400)
    assert out.exists(), done.stdout[-3000:] + done.stderr[-2000:]
    r = json.loads(out.read_text())
    (ROOT / "tests" / "_out" / "tools.json").write_text(json.dumps(r, indent=1))
    assert r["ok"], r.get("error")
    assert r["moving"][0] == "Cart" and r["way"] > 1.5
    assert r["light"][:4] == ["CYCLES", True, "SHADOWS", True] and r["light"][4] > 0
    assert r["physics"] == ["FINISHED"]
    assert r["slip"] < 0.25 and r["rides"] > 0.5, "a block on the moving box rides along"
    assert r["jelly"][0] > 0.5 and r["jelly"][1] == ["Basis", "Lean X", "Lean Y", "Squash", "Foot"]
    assert r["post"][0] > 0.2 or r["post"][1] > 20, "the moving box pushes over what stands in its way"
    assert r["back"] < 1e-4 and all(r["cleared"]), "without physics everything is where it was put"
    b = r["break"]
    assert b["pieces"] > 25 and b["hidden"] and b["shown"] and b["moved"] > 0.05 and b["deepest"] < -0.05 and -0.2 < b["ball"] < 0.6, b
    assert r["stands"][0] > 0.99 and r["stands"][1] < 0.02, r["stands"]
    assert r["whole"]
    assert r["sign"][1] < 0.05 and r["sign"][2] > 0, "a sign hangs upright on the wall and faces the camera"
    assert all(r["paint"]) and r["hdri"] > 10000 and r["cloudy"]
    np.testing.assert_allclose(r["aim"], [-1 / 5**0.5, 0, 2 / 5**0.5], atol=2e-3)
    assert r["names"] == ["clip with 3D.mp4", "clip with 3D 2.mp4"] and r["output"] == ["FFMPEG", "MPEG4"]
    assert r["removed"] == [True, True, ""]
