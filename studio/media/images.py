"""Still image reading and writing, including EXR and 16-bit PNG. Paths may contain any Unicode."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from studio.core.errors import StudioError


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def read_image(path: Path) -> np.ndarray:
    """Return display-referred RGB uint8. EXR is treated as scene-linear and clipped at 1."""
    path = Path(path)
    if path.suffix.lower() == ".exr":
        chans = read_exr(path)
        rgb = [chans.get(c) for c in "RGB"]
        if any(c is None for c in rgb):
            first = next(iter(chans.values()))
            rgb = [first] * 3
        return (linear_to_srgb(np.stack(rgb, -1)) * 255 + 0.5).astype(np.uint8)
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise StudioError("image_unreadable", f"“{path.name}” could not be read.")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_png(path: Path, img: np.ndarray, level: int = 1) -> None:
    """Lossless PNG. Gray or RGB, 8 or 16 bit. Written atomically so an interrupted job leaves no half files."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, level])
    if not ok:
        raise StudioError("write_failed", f"Could not encode {Path(path).name}.")
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    buf.tofile(tmp)
    tmp.replace(path)


def read_gray(path: Path) -> np.ndarray | None:
    try:
        data = np.fromfile(path, np.uint8)
    except FileNotFoundError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None


def write_exr(path: Path, channels: dict[str, np.ndarray], half: bool = False) -> None:
    import OpenEXR
    dtype = np.float16 if half else np.float32
    data = {k: np.ascontiguousarray(v, dtype) for k, v in channels.items()}
    path = Path(path)
    tmp = path.with_suffix(".tmp.exr")
    with OpenEXR.File({"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}, data) as f:
        f.write(str(tmp))
    tmp.replace(path)


def read_exr(path: Path) -> dict[str, np.ndarray]:
    import OpenEXR
    with OpenEXR.File(str(path), separate_channels=True) as f:
        return {k: np.asarray(c.pixels) for k, c in f.channels().items()}
