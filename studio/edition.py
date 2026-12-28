"""Which edition this is. The light one is for laptops without a graphics card of their own: a smaller download without the NVIDIA
part, and settings that a small computer can handle. Everything else is the same, and projects open in both.
"""

import os
from pathlib import Path

LIGHT = (Path(__file__).parent / "light").exists() or os.environ.get("VFX_STUDIO_EDITION") == "light"
NAME = "VFX Studio Light" if LIGHT else "VFX Studio"
QUALITY = "preview" if LIGHT else "balanced"  # first choice for depth and scenes
