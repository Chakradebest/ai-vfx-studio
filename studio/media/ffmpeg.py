"""Finding and running FFmpeg. Arguments are always lists; nothing goes through a shell."""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys

from studio.core.errors import StudioError

CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0


@functools.cache
def tool(name: str) -> str:
    p = os.environ.get(f"VFX_STUDIO_{name.upper()}") or shutil.which(name)
    if not p:
        raise StudioError("ffmpeg_missing", f"{name} was not found.",
                          "Install FFmpeg (winget install Gyan.FFmpeg) and restart the studio.")
    return p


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
    for name in ("cuda", "d3d11va", "vaapi"):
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
