"""Optional NVIDIA build of PyTorch for the packaged Windows app.

The packaged app contains the CPU build. The NVIDIA build adds gigabytes of NVIDIA libraries under NVIDIA's own license,
so it is not part of the release. It is downloaded from pytorch.org and pypi.org when the user asks, checked against the
SHA-256 values in ``uv.lock``, and used from the next start.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from collections.abc import Callable
from pathlib import Path

from studio.core.errors import Cancelled, StudioError
from studio.storage.files import app_home

_dll_dirs: list = []
LIST = Path(__file__).with_name("gpu_runtime.json")


def wheels() -> list[dict]:
    """[{name, url, sha256, size}], written by scripts/gpu_runtime.py when the app is packaged."""
    return json.loads(LIST.read_text()) if LIST.exists() else []


def folder() -> Path:
    key = hashlib.sha256("".join(w["sha256"] for w in wheels()).encode()).hexdigest()[:12]
    return app_home() / "gpu-runtime" / key


def is_offered() -> bool:
    from studio.gpu.monitor import hardware
    return bool(getattr(sys, "frozen", False) and wheels() and hardware()["gpu"] and sys.platform == "win32")


def is_ready() -> bool:
    return bool(wheels()) and (folder() / "ready").exists()


def activate() -> None:
    """Put the downloaded build before the bundled one. Must run before anything imports torch."""
    if getattr(sys, "frozen", False) and is_ready():
        sys.path.insert(0, str(folder()))
        if sys.platform == "win32":  # PyTorch looks for these beside python.exe, which a packaged app does not have
            dirs = sorted({str(f.parent) for f in (folder() / "nvidia").rglob("*.dll")})
            _dll_dirs.extend(os.add_dll_directory(d) for d in dirs)
            os.environ["PATH"] = os.pathsep.join([*dirs, os.environ.get("PATH", "")])


def download(progress: Callable[[float, str], None] = lambda f, m: None, cancelled: Callable[[], bool] = lambda: False) -> Path:
    items, out = wheels(), folder()
    total = sum(w["size"] for w in items)
    out.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(out.parent).free < 4 * total:
        raise StudioError("disk_full", "There is not enough free disk space for GPU support.",
                          f"Free at least {4 * total / 1e9:.0f} GB and try again.")
    base = 0
    for w in items:
        mark = out / f".{w['sha256'][:16]}"
        if not mark.exists():
            part = out.parent / f"{w['sha256'][:16]}.part"
            _fetch(w, part, lambda n, base=base: progress((base + n) / total, f"{(base + n) / 1e6:,.0f} of {total / 1e6:,.0f} MB"), cancelled)
            _unpack(part, out)
            mark.touch()
            part.unlink()
        base += w["size"]
    (out / "ready").touch()
    return out


def _fetch(w: dict, part: Path, progress, cancelled) -> None:
    have = part.stat().st_size if part.exists() else 0
    if have < w["size"]:
        try:
            req = urllib.request.Request(w["url"], headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if r.status == 206 else "wb") as f:
                n = have if r.status == 206 else 0
                while block := r.read(1 << 20):
                    if cancelled():
                        raise Cancelled
                    f.write(block)
                    n += len(block)
                    progress(n)
        except OSError as e:
            raise StudioError("download_failed", f"{w['name']} could not be downloaded.",
                              "Check the internet connection and try again. The download continues where it stopped.", {"error": str(e)}) from e
    h = hashlib.sha256()
    with open(part, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    if h.hexdigest() != w["sha256"]:
        part.unlink()
        raise StudioError("model_corrupt", f"{w['name']} did not match its published checksum and was removed.", "Download it again.")


def _unpack(wheel: Path, out: Path) -> None:
    root = out.resolve()
    with zipfile.ZipFile(wheel) as z:
        for i in z.infolist():
            if not (root / i.filename).resolve().is_relative_to(root):
                raise StudioError("model_corrupt", "A downloaded package contains unsafe paths and was not installed.")
        z.extractall(root)
