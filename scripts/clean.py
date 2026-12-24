"""Free disk space: remove files that can be made again, and only when all work is safely on GitHub.

    uv run python scripts/clean.py            shows what would go, removes nothing
    uv run python scripts/clean.py --apply    removes it
    ... --all                                 also the installed libraries (.venv); the next start installs them again

Source files, projects, footage, downloaded AI models and settings are never touched.
"""

import argparse
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ("build", "out", "dist/VFX Studio", "dist/VFX Studio.app", "dist/dmg", ".blender", ".data", ".pytest_cache", ".ruff_cache", "tests/_out")
PRECIOUS = (".vfxproj", ".blend")


def git(root: Path, *a: str) -> str:
    return subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True, text=True).stdout.strip()


def problems(root: Path) -> list[str]:
    """Reasons why something could be lost."""
    out = []
    if n := len(git(root, "status", "--porcelain").splitlines()):
        out.append(f"{n} changed or new files are not committed.")
    if git(root, "stash", "list"):
        out.append("There are stashed changes.")
    git(root, "fetch", "--quiet", "--all")
    if n := git(root, "log", "--branches", "--not", "--remotes", "--oneline"):
        out.append(f"{len(n.splitlines())} commits are not on GitHub.")
    return out


def targets(root: Path, everything: bool = False) -> list[Path]:
    found = [root / g for g in (*GENERATED, *((".venv",) if everything else ()))]
    found += [p for top in ("studio", "blender_addon", "scripts", "tests", "examples") for p in (root / top).rglob("__pycache__")]
    keep = []
    for p in found:
        if not p.exists() or p.is_symlink():
            continue
        if git(root, "ls-files", "--", str(p)):  # Git knows files in it, so it is not only generated
            continue
        if p.name != ".venv" and any(f.suffix in PRECIOUS for f in p.rglob("*")):
            sys.stdout.write(f"Kept, because it contains a project: {p}\n")
            continue
        keep.append(p)
    return keep


def size(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--apply", action="store_true")
    a.add_argument("--all", action="store_true")
    a = a.parse_args()
    if why := problems(ROOT):
        sys.stdout.write("Nothing was removed.\n" + "\n".join(f"- {w}" for w in why) + "\nCommit and push first.\n")
        return 1
    total = 0
    for p in targets(ROOT, a.all):
        n = size(p)
        total += n
        sys.stdout.write(f"{n / 1e6:9,.1f} MB  {p.relative_to(ROOT)}\n")
        if a.apply:
            def writable(fn, path, _):
                os.chmod(path, stat.S_IWRITE)
                fn(path)
            shutil.rmtree(p, onexc=writable)
    sys.stdout.write(f"{total / 1e6:9,.1f} MB  {'removed' if a.apply else 'can be removed; add --apply'}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
