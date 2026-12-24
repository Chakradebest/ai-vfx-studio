"""Lens profiles: a measured focal length and distortion that can be reused for other shots with the same lens and zoom."""

from __future__ import annotations

import time

from studio.core.camera import Intrinsics, focal_px_to_mm
from studio.storage.files import app_home, read_json, write_json


def load() -> dict[str, dict]:
    d = read_json(app_home() / "lens_profiles.json", {})
    return d if isinstance(d, dict) else {}


def save(name: str, k: Intrinsics, sensor_width_mm: float) -> dict:
    """Distortion terms work on normalized coordinates, so a profile holds for any resolution of the same framing."""
    p = {"focal_mm": round(focal_px_to_mm(k.fx, sensor_width_mm, k.width), 4), "sensor_width_mm": sensor_width_mm,
         "distortion": [k.k1, k.k2, k.p1, k.p2], "created": time.time()}
    write_json(app_home() / "lens_profiles.json", {**load(), name: p})
    return p


def remove(name: str) -> None:
    write_json(app_home() / "lens_profiles.json", {k: v for k, v in load().items() if k != name})


def apply(camera: dict, name: str | None) -> None:
    """Put a profile into the project's camera settings, or take it out again."""
    camera.pop("known_distortion", None)
    camera["profile"] = None
    p = load().get(name) if name else None
    if p:
        camera.update(mode="fixed", focal_mm=p["focal_mm"], sensor_width_mm=p["sensor_width_mm"], known_distortion=p["distortion"], profile=name)
    elif camera["mode"] == "fixed" and name is None:
        camera["mode"] = "auto"
