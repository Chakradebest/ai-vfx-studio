import importlib.util
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("clean", Path(__file__).parents[2] / "scripts/clean.py")
clean = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clean)


@pytest.fixture
def repo(tmp_path):
    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *a], cwd=tmp_path / "work", check=True, capture_output=True)
    subprocess.run(["git", "init", "-q", "--bare", str(tmp_path / "remote")], check=True)
    subprocess.run(["git", "clone", "-q", str(tmp_path / "remote"), str(tmp_path / "work")], check=True, capture_output=True)
    w = tmp_path / "work"
    (w / ".gitignore").write_text("build/\ndist/\ntests/_out/\n")
    git("add", ".")
    git("commit", "-qm", "1")
    git("push", "-q", "origin", "HEAD")
    return w, git


def test_refuses_while_work_exists_only_here(repo):
    w, git = repo
    assert clean.problems(w) == []
    (w / "new.py").write_text("x")
    assert "not committed" in clean.problems(w)[0]
    git("add", ".")
    git("commit", "-qm", "2")
    assert "not on GitHub" in clean.problems(w)[0]
    git("push", "-q", "origin", "HEAD")
    assert clean.problems(w) == []


def test_only_generated_folders_without_projects_are_offered(repo):
    w, git = repo
    for f in ("build/a.o", "dist/VFX Studio/x.dll", "dist/addon.zip", "tests/_out/My shot.vfxproj/project.json"):
        (w / f).parent.mkdir(parents=True, exist_ok=True)
        (w / f).write_text("x")
    assert sorted(p.name for p in clean.targets(w)) == ["VFX Studio", "build"]
    git("add", "-f", "build/a.o")
    assert [p.name for p in clean.targets(w)] == ["VFX Studio"], "a folder with tracked files is never generated only"
