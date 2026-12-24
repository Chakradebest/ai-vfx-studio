"""Finding and running FFmpeg. Arguments are always lists; nothing goes through a shell."""

from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from studio.core.errors import StudioError

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


@functools.cache
def tool(name: str) -> str:
    """An installed FFmpeg when it is recent enough, because it usually offers more hardware support. Otherwise the bundled one.

    Programs started from the macOS Finder do not see Homebrew on PATH, so its folders are searched too.
    """
    if p := os.environ.get(f"VFX_STUDIO_{name.upper()}"):
        return p
    places = os.pathsep.join([os.environ.get("PATH", ""), "/opt/homebrew/bin", "/usr/local/bin"])
    p = shutil.which(name, path=places)
    if p and _recent(p):
        return p
    try:
        import imageio_ffmpeg
        return str(Path(imageio_ffmpeg.get_ffmpeg_exe()))
    except (ImportError, RuntimeError) as e:
        raise StudioError("ffmpeg_missing", f"{name} 5.1 or newer was not found.", INSTALL) from e


INSTALL = "Install FFmpeg and restart the studio: " + {
    "win32": "winget install Gyan.FFmpeg", "darwin": "brew install ffmpeg"}.get(sys.platform, "sudo apt install ffmpeg")


def _recent(exe: str) -> bool:
    """FFmpeg 5.1 introduced -fps_mode. Builds without a release number come from the development branch."""
    try:
        m = re.search(r"version n?(\d+)\.(\d+)", run([exe, "-version"], 20).stdout.decode(errors="replace"))
    except (OSError, subprocess.SubprocessError):
        return False
    return m is None or (int(m[1]), int(m[2])) >= (5, 1)


def popen(args: list[str], **kw) -> subprocess.Popen:
    kw.setdefault("stdin", subprocess.DEVNULL)  # never let a child share the worker's command pipe
    return subprocess.Popen(args, creationflags=CREATE_NO_WINDOW, **kw)


def run(args: list[str], timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, creationflags=CREATE_NO_WINDOW)


@functools.cache
def hw_decoders() -> tuple[str, ...]:
    """Hardware decode paths that this FFmpeg build offers and this machine can open."""
    listed = run([tool("ffmpeg"), "-hide_banner", "-hwaccels"]).stdout.decode().split()
    ok = []
    for name in ("cuda", "d3d11va", "videotoolbox", "vaapi"):
        if name in listed:
            r = run([tool("ffmpeg"), "-v", "error", "-init_hw_device", name, "-f", "lavfi", "-i", "nullsrc=s=16x16",
                     "-frames:v", "1", "-f", "null", "-"])
            if r.returncode == 0:
                ok.append(name)
    return tuple(ok)


@functools.cache
def has_encoder(name: str) -> bool:
    r = run([tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=s=256x256:r=25", "-frames:v", "3",
             "-c:v", name, "-f", "null", "-"])
    return r.returncode == 0
