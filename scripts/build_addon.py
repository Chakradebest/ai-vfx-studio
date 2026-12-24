"""Build dist/vfx_tracking_studio-<version>.zip, installable in Blender 4.2 and later as an extension."""

import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "blender_addon" / "vfx_tracking_studio"


def sync_schema() -> None:
    shutil.copyfile(ROOT / "studio" / "schemas" / "exchange.py", SRC / "exchange.py")


def build(out: Path = ROOT / "dist") -> Path:
    sync_schema()
    version = re.search(r'^version = "(.+?)"', (SRC / "blender_manifest.toml").read_text(), re.M).group(1)
    out.mkdir(exist_ok=True)
    target = out / f"vfx_tracking_studio-{version}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(SRC.glob("*")):
            if f.suffix in (".py", ".toml"):
                z.write(f, f.name)
    return target


if __name__ == "__main__":
    sys.stdout.write(f"{build()}\n")
