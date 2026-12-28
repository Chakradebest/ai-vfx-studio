"""The AI models: what exists, whether it is there, and explicit verified downloads.

The models the app needs for its normal work come with it. Better and slower ones can be downloaded. Nothing is downloaded unless the
user asks for it. Every file is checked against a SHA-256 recorded here. The files are ONNX graphs, which hold numbers and no code.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from studio.core.errors import Cancelled, StudioError
from studio.storage.files import app_home

URL = "https://github.com/Chakradebest/ai-vfx-studio/releases/download/models-1"
BUNDLED = Path(__file__).resolve().parents[2] / "assets" / "models"


@dataclass(frozen=True)
class ModelSpec:
    id: str
    task: str  # segmentation, depth, lens, kinds
    title: str
    note: str
    license: str
    page: str  # the original model
    files: dict  # name: (size, sha256)
    included: bool = False

    @property
    def size(self) -> int:
        return sum(s for s, _ in self.files.values())


def _catalogue() -> dict[str, ModelSpec]:
    raw = json.loads((Path(__file__).parent / "models.json").read_text(encoding="utf-8"))
    return {k: ModelSpec(k, **{**v, "files": {n: tuple(f) for n, f in v["files"].items()}}) for k, v in raw.items()}


MODELS = _catalogue()


def models_dir() -> Path:
    return Path(os.environ.get("VFX_STUDIO_MODELS") or app_home() / "models")


def model_path(model_id: str) -> Path:
    """Where the model is, or where a download would go."""
    spec = MODELS[model_id]
    if all((BUNDLED / model_id / n).exists() for n in spec.files):
        return BUNDLED / model_id
    return models_dir() / model_id


def is_installed(model_id: str) -> bool:
    d = model_path(model_id)
    try:
        return all((d / n).stat().st_size == size for n, (size, _) in MODELS[model_id].files.items())
    except OSError:
        return False


def best(task: str) -> str | None:
    """The installed model a job uses when the user has not chosen one."""
    return next((m.id for m in MODELS.values() if m.task == task and is_installed(m.id)), None)


def require(model_id: str) -> Path:
    from studio.ai.runtime import available
    if not available():
        raise StudioError("ai_missing", "The AI engine does not start on this computer.", "Everything else keeps working without it. Details are in worker.log.")
    if not is_installed(model_id):
        spec = MODELS[model_id]
        raise StudioError("model_missing", f"{spec.title} is not downloaded.",
                          f"Download it in System ({spec.size / 1e6:.0f} MB, {spec.license}).", {"model": model_id})
    return model_path(model_id)


def download(model_id: str, progress: Callable[[float, str], None] = lambda f, m: None, cancelled: Callable[[], bool] = lambda: False,
             folder: Path | None = None) -> Path:
    spec, d = MODELS[model_id], Path(folder or models_dir()) / model_id
    d.mkdir(parents=True, exist_ok=True)
    base = 0
    for name, (size, sha) in spec.files.items():
        f, part = d / name, d / (name + ".part")
        if not (f.exists() and f.stat().st_size == size):
            _fetch(f"{URL}/{model_id}.{name}", part, size, spec, lambda n, b=base: progress((b + n) / spec.size, f"{(b + n) / 1e6:.0f} of {spec.size / 1e6:.0f} MB"), cancelled)
            h = hashlib.sha256()
            with open(part, "rb") as q:
                while block := q.read(1 << 22):
                    h.update(block)
            if h.hexdigest() != sha:
                part.unlink()
                raise StudioError("model_corrupt", f"{spec.title} did not match its checksum and was removed.", "Download it again.")
            part.replace(f)
        base += size
    return d


def _fetch(url: str, part: Path, size: int, spec: ModelSpec, progress, cancelled) -> None:
    have = part.stat().st_size if part.exists() else 0
    if have == size:
        return
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    try:
        with urllib.request.urlopen(req, timeout=30) as r, open(part, "ab" if r.status == 206 else "wb") as f:
            done = have if r.status == 206 else 0
            while block := r.read(1 << 18):
                if cancelled():
                    raise Cancelled
                f.write(block)
                done += len(block)
                progress(done)
    except OSError as e:
        raise StudioError("download_failed", f"{spec.title} could not be downloaded.",
                          "Check the internet connection and try again. The download continues where it stopped.", {"error": str(e)}) from e


def drop_old_files() -> int:
    """Versions up to 0.1.4 kept PyTorch weights and a PyTorch build in the data folder. This version cannot use them. Returns bytes freed."""
    import shutil
    freed = 0
    for d in ("sam2.1-small", "sam2.1-base-plus", "sam2.1-tiny", "depth-anything-v2-small"):
        f = models_dir() / d / "model.safetensors"
        if f.exists():
            freed += f.stat().st_size
            for n in ("model.safetensors", "config.json", "verified.json"):
                (f.parent / n).unlink(missing_ok=True)
            if not any(f.parent.iterdir()):
                f.parent.rmdir()
    old = app_home() / "gpu-runtime"
    if old.exists():
        freed += sum(x.stat().st_size for x in old.rglob("*") if x.is_file())
        shutil.rmtree(old, ignore_errors=True)
    return freed
