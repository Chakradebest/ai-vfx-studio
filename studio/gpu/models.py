"""Optional AI models: what exists, whether it is installed, and explicit verified downloads.

Nothing is downloaded unless the user asks for it. Every file is pinned to a revision and checked against a
SHA-256 recorded here before it is used. Weights are safetensors, which cannot run code when loaded.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import sys
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from studio.core.errors import Cancelled, StudioError
from studio.storage.files import app_home


@dataclass(frozen=True)
class ModelSpec:
    id: str
    task: str  # segmentation, depth
    title: str
    repo: str
    revision: str
    size: int
    sha256: str
    license: str
    vram_mb: int
    note: str
    files: tuple = ("config.json", "model.safetensors")

    @property
    def page(self) -> str:
        return f"https://huggingface.co/{self.repo}"


MODELS = {m.id: m for m in (
    ModelSpec("sam2.1-small", "segmentation", "SAM 2.1 Small", "facebook/sam2.1-hiera-small",
              "ee5bba1d82bb8749febdf90f45e84b687142ba03", 184305280,
              "0a4067b11ce1e23d5229203f11c718a823060d15a4b23fa2372a7d4b77cbbc60", "Apache-2.0", 2500,
              "Object selection and video propagation. Good default."),
    ModelSpec("sam2.1-base-plus", "segmentation", "SAM 2.1 Base+", "facebook/sam2.1-hiera-base-plus",
              "b7320756a13354e7530a63935656d35b2f91a290", 323476296,
              "2012733a0de5d03efd1bba550a2847c4551be9ef2e0d497c83074df66189f780", "Apache-2.0", 3500,
              "Cleaner outlines on difficult objects, slower."),
    ModelSpec("sam2.1-tiny", "segmentation", "SAM 2.1 Tiny", "facebook/sam2.1-hiera-tiny",
              "de431c4043854a71d8101e17995dfe596bf101a5", 155908064,
              "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7", "Apache-2.0", 2000,
              "Fastest. For small GPUs or the CPU."),
    ModelSpec("depth-anything-v2-small", "depth", "Depth Anything V2 Small", "depth-anything/Depth-Anything-V2-Small-hf",
              "5426e4f0f36572d16453bbda7a8389317b1bef99", 99173660,
              "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70", "Apache-2.0", 1500,
              "Relative depth: correct order and shape, no units. The studio scales it with the camera solve."),
)}


def models_dir() -> Path:
    return Path(os.environ.get("VFX_STUDIO_MODELS") or app_home() / "models")


def model_path(model_id: str) -> Path:
    return models_dir() / model_id


def is_installed(model_id: str) -> bool:
    """Installed means the verified marker matches the pinned hash and the weights have the expected size."""
    spec, d = MODELS[model_id], model_path(model_id)
    try:
        mark = json.loads((d / "verified.json").read_text())
        return mark["sha256"] == spec.sha256 and (d / "model.safetensors").stat().st_size == spec.size
    except (OSError, ValueError, KeyError):
        return False


def load_torch():
    """Import PyTorch. On macOS it must come after pycolmap: in the other order their OpenMP libraries abort the process."""
    if sys.platform == "darwin":
        import pycolmap  # noqa: F401
    import torch
    return torch


def ai_runtime() -> dict:
    """Whether PyTorch is present and what it can use."""
    try:
        torch = load_torch()
    except ImportError as e:
        if importlib.util.find_spec("torch"):
            logging.getLogger("studio.worker").error("PyTorch is installed but does not start: %s", e)
        return {"torch": None, "device": None}
    dev = pick_device()
    return {"torch": torch.__version__, "device": dev,
            "name": torch.cuda.get_device_name(0) if dev == "cuda" else "Apple GPU" if dev == "mps" else None}


def pick_device(device: str = "auto") -> str:
    """cuda on NVIDIA, mps on Apple silicon, otherwise cpu."""
    torch = load_torch()
    if device == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if sys.platform == "darwin" and torch.backends.mps.is_available() and os.environ.get("VFX_STUDIO_MPS", "1") != "0":
        return "mps"
    return "cpu"


def require(model_id: str) -> Path:
    if ai_runtime()["torch"] is None:
        raise StudioError("ai_missing", "The AI components are not installed.",
                          "Install them with: uv sync --extra ai. Everything else keeps working without them.")
    if not is_installed(model_id):
        spec = MODELS[model_id]
        raise StudioError("model_missing", f"{spec.title} is not downloaded.",
                          f"Download it in Diagnostics ({spec.size / 1e6:.0f} MB, {spec.license}).", {"model": model_id})
    return model_path(model_id)


def download(model_id: str, progress: Callable[[float, str], None] = lambda f, m: None,
             cancelled: Callable[[], bool] = lambda: False) -> Path:
    spec, d = MODELS[model_id], model_path(model_id)
    if is_installed(model_id):
        return d
    d.mkdir(parents=True, exist_ok=True)
    for name in spec.files:
        url = f"https://huggingface.co/{spec.repo}/resolve/{spec.revision}/{name}"
        part = d / (name + ".part")
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=30) as r, open(part, "ab" if r.status == 206 else "wb") as f:
                done = have if r.status == 206 else 0
                while block := r.read(1 << 18):
                    if cancelled():
                        raise Cancelled
                    f.write(block)
                    done += len(block)
                    if name.endswith(".safetensors"):
                        progress(done / spec.size, f"{done / 1e6:.0f} of {spec.size / 1e6:.0f} MB")
        except OSError as e:
            if getattr(e, "code", None) == 416 and part.exists():
                pass  # already complete
            else:
                raise StudioError("download_failed", f"{spec.title} could not be downloaded.",
                                  "Check the internet connection and try again. The download continues where it stopped.",
                                  {"error": str(e)}) from e
        part.replace(d / name)
    h = hashlib.sha256()
    with open(d / "model.safetensors", "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    if h.hexdigest() != spec.sha256:
        (d / "model.safetensors").unlink()
        raise StudioError("model_corrupt", f"{spec.title} did not match its published checksum and was removed.",
                          "Download it again.")
    (d / "verified.json").write_text(json.dumps({"sha256": spec.sha256, "revision": spec.revision, "license": spec.license}))
    return d
