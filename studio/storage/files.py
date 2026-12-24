"""Small file helpers: atomic writes, fingerprints, app folders."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path


def app_home() -> Path:
    """Folder for models, settings and logs. Override with VFX_STUDIO_HOME."""
    p = Path(os.environ.get("VFX_STUDIO_HOME") or Path.home() / ".ai-vfx-studio")
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_atomic(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path: Path, obj) -> None:
    write_atomic(path, json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False).encode())


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def fingerprint(path: Path, chunk: int = 1 << 20) -> dict:
    """Fast content identity: size plus SHA-256 of the first, middle and last megabyte.

    Reading a whole 4K 240 fps file only to hash it would take longer than tracking it.
    """
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with open(path, "rb") as f:
        for off in sorted({0, max(0, size // 2 - chunk // 2), max(0, size - chunk)}):
            f.seek(off)
            h.update(f.read(chunk))
    return {"algorithm": "sha256-3x1MiB", "size": size, "value": h.hexdigest()}


def stable_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]
