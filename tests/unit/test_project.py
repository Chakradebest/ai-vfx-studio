import json

import numpy as np
import pytest

from studio.core.errors import StudioError
from studio.jobs.services import activate_solve, track_folder
from studio.storage.files import fingerprint
from studio.storage.project import Project, recent_projects, remember_recent


@pytest.fixture
def project(tmp_path):
    src = tmp_path / "clip.mp4"
    src.write_bytes(b"x" * 5000)
    p = Project.create(tmp_path, "Shot 1")
    p.data["media"] = {"path": str(src), "relative": "../clip.mp4", "fingerprint": fingerprint(src), "frame_count": 100, "fps": 24.0}
    p.save()
    return p


def test_save_and_reopen(project):
    x = project.new_layer("Wall")
    x.feather = 3.5
    project.put_layer(x)
    project.data["range"] = [10, 20]
    project.save()
    q = Project.open(project.root)
    assert q.layer(x.id).feather == 3.5 and q.frame_range == (10, 20) and q.data["id"] == project.data["id"]


def test_names_are_made_safe(tmp_path):
    assert Project.create(tmp_path, 'a/b:c*?"').root.parent == tmp_path
    with pytest.raises(StudioError):
        Project.create(tmp_path, 'a/b:c*?"')


def test_damaged_newer_and_foreign_projects(project):
    f = project.root / "project.json"
    good = json.loads(f.read_text(encoding="utf-8"))
    for text, code in (("{", "project_damaged"), (json.dumps({**good, "version": 99}), "project_newer"), ('{"schema": "x"}', "project_invalid")):
        f.write_text(text)
        with pytest.raises(StudioError) as e:
            Project.open(project.root)
        assert e.value.code == code


def test_missing_media_and_relink(project, tmp_path):
    src = tmp_path / "clip.mp4"
    moved = tmp_path / "other.mp4"
    src.rename(moved)
    with pytest.raises(StudioError) as e:
        project.media_path()
    assert e.value.code == "media_missing"
    assert project.relink(moved) is True
    assert project.media_path() == moved
    moved.write_bytes(b"y" * 5000)
    assert project.relink(moved) is False


def test_moving_project_and_footage_together_keeps_the_link(project, tmp_path):
    import shutil
    new = tmp_path / "moved"
    new.mkdir()
    shutil.move(tmp_path / "clip.mp4", new / "clip.mp4")
    shutil.move(project.root, new / project.root.name)
    assert Project.open(new / project.root.name).media_path().parent == new


def test_track_cache_key_follows_everything_that_matters(project):
    key = lambda **t: track_folder(project, {"preset": "balanced", **t})[1]["key"]  # noqa: E731
    base = key()
    assert key() == base and key(device="cpu") == base, "the processor must not invalidate results"
    assert key(max_points=500) != base
    project.data["range"] = [0, 50]
    assert key() != base
    project.data["range"] = None
    project.data["exclude_regions"] = [{"id": "a", "polygon": [[0, 0], [1, 0], [1, 1]], "frames": None}]
    assert key() != base
    project.data["exclude_regions"] = []
    project.media["fingerprint"]["value"] = "changed"
    assert key() != base


def test_excluded_mask_edits_invalidate_tracks(project):
    from studio.compositing.matte import MaskFiles
    x = project.new_layer()
    x.exclude_from_tracking = True
    project.put_layer(x)
    a = track_folder(project, {})[1]["key"]
    MaskFiles(project, x.id).write(3, np.zeros((8, 8), np.uint8), key=True)
    assert track_folder(project, {})[1]["key"] != a


def test_switching_solves_restores_their_alignment(project):
    e = lambda i, a: {"id": i, "alignment": np.diag([a, a, a, 1.0]).tolist(), "metric": False}  # noqa: E731
    project.data["solves"] = [e("a", 1), e("b", 2)]
    activate_solve(project, "a")
    project.data["alignment"] = np.diag([5, 5, 5, 1.0]).tolist()
    project.data["scene"]["metric"] = True
    activate_solve(project, "b")
    assert project.data["alignment"][0][0] == 2 and not project.data["scene"]["metric"]
    activate_solve(project, "a")
    assert project.data["alignment"][0][0] == 5 and project.data["scene"]["metric"]


def test_recent_projects(project):
    remember_recent(project)
    remember_recent(project)
    assert [r["path"] for r in recent_projects()].count(str(project.root)) == 1


def test_version_is_the_same_everywhere():
    import tomllib
    from pathlib import Path

    from studio import __version__
    assert tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"] == __version__
