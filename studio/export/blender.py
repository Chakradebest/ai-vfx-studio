"""Find installed Blender versions and install the add-on through Blender's own command line."""

from __future__ import annotations

import os
import re
import shutil
import sys
from pathlib import Path

from studio.core.errors import StudioError
from studio.media.ffmpeg import run

OLDEST = (4, 2)


def addon_zip() -> Path | None:
    """The add-on file: next to the package in the packaged app, in dist/ when run from source."""
    pkg = Path(__file__).resolve().parents[1]
    found = sorted(pkg.glob("vfx_tracking_studio-*.zip")) or sorted((pkg.parent / "dist").glob("vfx_tracking_studio-*.zip"))
    return found[-1] if found else None


def version(exe: Path) -> tuple[int, int] | None:
    try:
        m = re.search(r"Blender (\d+)\.(\d+)", run([str(exe), "--version"], 60).stdout.decode(errors="replace"))
    except Exception:  # not runnable, so not usable
        return None
    return (int(m[1]), int(m[2])) if m else None


def candidates() -> list[Path]:
    env = os.environ.get("VFX_STUDIO_BLENDER")
    if env:
        return [Path(p) for p in env.split(os.pathsep) if Path(p).exists()]
    home, out = Path.home(), []
    if sys.platform == "win32":
        for root in {os.environ.get("ProgramFiles", "C:/Program Files"), "C:/Program Files"}:
            out += Path(root).glob("Blender Foundation/*/blender.exe")
        out += Path("C:/").glob("blender*/blender.exe")
        out += [Path("C:/Program Files (x86)/Steam/steamapps/common/Blender/blender.exe")]
    elif sys.platform == "darwin":
        for root in (Path("/Applications"), home / "Applications"):
            out += root.glob("Blender*.app/Contents/MacOS/Blender")
    else:
        for root in (Path("/opt"), home, home / "Applications", home / "Downloads"):
            out += root.glob("blender*/blender")
        out += [Path("/snap/bin/blender"), home / ".local/share/Steam/steamapps/common/Blender/blender"]
    if p := shutil.which("blender"):
        out.append(Path(p).resolve())
    return list(dict.fromkeys(p for p in out if p.is_file()))


def find() -> list[tuple[tuple[int, int], Path]]:
    """Usable Blender programs, newest first."""
    found = [(v, p) for p in candidates() if (v := version(p)) and v >= OLDEST]
    return sorted(found, key=lambda x: x[0], reverse=True)


def install_addon(exe: Path) -> str:
    z = addon_zip()
    if z is None:
        raise StudioError("addon_missing", "The add-on file has not been built.", "Run: uv run python scripts/build_addon.py")
    r = run([str(exe), "--command", "extension", "install-file", "--repo", "user_default", "--enable", str(z)], 120)
    text = (r.stdout + r.stderr).decode(errors="replace")
    if r.returncode != 0 or "error" in text.lower():
        raise StudioError("addon_failed", "Blender could not install the add-on.",
                          "Install it by hand: Edit, Preferences, Add-ons, Install from Disk.", {"blender": text[-600:]})
    return z.name
