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
    sys.path.insert(0, str(ROOT / "scripts"))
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
