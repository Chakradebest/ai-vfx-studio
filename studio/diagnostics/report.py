"""Versions and hardware in one dictionary, for the Diagnostics workspace and benchmark reports."""

from __future__ import annotations

import sys
from importlib import metadata

from studio.gpu.models import MODELS, ai_runtime, is_installed
from studio.gpu.monitor import hardware
from studio.media.ffmpeg import hw_decoders, run, tool


def environment() -> dict:
    def v(name: str) -> str | None:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None
    try:
        ff = run([tool("ffmpeg"), "-version"]).stdout.decode().split("\n")[0].split(" ")[2]
        dec = list(hw_decoders())
    except Exception:
        ff, dec = None, []
    return {"hardware": hardware(), "python": sys.version.split()[0],
            "packages": {n: v(n) for n in ("numpy", "scipy", "opencv-python-headless", "pycolmap", "av", "pyside6-essentials",
                                            "torch", "transformers", "openexr")},
            "ffmpeg": ff, "hardware_decoders": dec, "ai": ai_runtime(),
            "models": {m: is_installed(m) for m in MODELS}}
