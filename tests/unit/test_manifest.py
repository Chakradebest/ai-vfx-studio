import copy
import json

import numpy as np
import pytest

from studio.schemas import exchange as x


@pytest.fixture
def scene(tmp_path):
    (tmp_path / "data").mkdir()
    np.savez(tmp_path / "data/camera.npz", a=1)
    d = {"schema": x.SCHEMA, "schema_version": x.SCHEMA_VERSION, "project": {"id": "p", "name": "n"},
         "timing": {"fps_num": 24, "fps_den": 1, "frame_count": 3, "frame_start": 1},
         "camera": {"file": "data/camera.npz", "width": 10, "height": 10, "fx": 9, "fy": 9, "cx": 5, "cy": 5, "lens_mm": 30, "sensor_width_mm": 36,
                    "shift_x": 0, "shift_y": 0, "pixel_aspect_x": 1, "pixel_aspect_y": 1},
         "scene": {"metric": False, "typical_distance": 4.0}, "masks": []}
    return tmp_path, d


def write(root, d):
    (root / "scene.json").write_text(json.dumps(d))
    return x.load(str(root))


def test_valid_manifest_loads(scene):
    d, root = write(*scene)
    assert d["project"]["id"] == "p"


@pytest.mark.parametrize("path", ["../secret.txt", "C:/Windows/win.ini", "/etc/passwd", "a/../../b", "data\\..\\..\\x", ""])
def test_paths_cannot_leave_the_folder(scene, path):
    root, d = scene
    d["camera"]["file"] = path
    with pytest.raises(x.ManifestError):
        write(root, d)


@pytest.mark.parametrize("change", [
    lambda d: d["camera"].update(lens_mm=0), lambda d: d["camera"].update(fx=float("nan")), lambda d: d["timing"].update(frame_count=-1),
    lambda d: d.update(schema="other"), lambda d: d.pop("scene"), lambda d: d["camera"].update(width=True),
    lambda d: d["masks"].append({"id": "../a", "name": "a", "depth_mode": "front", "pattern": "masks/{frame:06d}.png"}),
    lambda d: d.update(schema_version="9.0"), lambda d: d.update(schema_version="abc")])
def test_bad_values_are_refused(scene, change):
    root, d = scene
    change(d)
    with pytest.raises(x.ManifestError):
        write(root, d)


def test_missing_files_are_named(scene):
    root, d = scene
    d["masks"] = [{"id": "a", "name": "Wall", "depth_mode": "front", "pattern": "masks/a/{frame:06d}.png"}]
    with pytest.raises(x.ManifestError) as e:
        write(root, d)
    assert "masks/a/000001.png" in str(e.value) and "000003" in str(e.value)


def test_migration_from_1_0(scene):
    root, d = scene
    old = copy.deepcopy(d)
    old["schema_version"] = "1.0"
    old["units"] = "meters"
    del old["scene"]["metric"]
    new, _ = write(root, old)
    assert new["schema_version"] == x.SCHEMA_VERSION and new["scene"]["metric"] is True


def test_not_json(tmp_path):
    (tmp_path / "scene.json").write_text("{")
    with pytest.raises(x.ManifestError):
        x.load(str(tmp_path))


def test_addon_carries_the_same_validator():
    from pathlib import Path
    root = Path(x.__file__).resolve().parents[2]
    assert (root / "blender_addon/vfx_tracking_studio/exchange.py").read_bytes() == Path(x.__file__).read_bytes(), "run scripts/build_addon.py"
