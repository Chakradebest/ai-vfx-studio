# PyInstaller: uv run pyinstaller scripts/vfx_studio.spec --noconfirm
# Produces dist/VFX Studio (Windows, Linux) or dist/VFX Studio.app (macOS). With VFX_STUDIO_EDITION=light it is VFX Studio Light.
# The models have to be in assets/models first: uv run python scripts/fetch_models.py
import json
import os
import sys
import tomllib
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, copy_metadata

root = Path(SPECPATH).parent
light = os.environ.get("VFX_STUDIO_EDITION") == "light"
name = "VFX Studio Light" if light else "VFX Studio"
version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
datas = [(str(root / "studio/app" / f), "studio/app") for f in ("icons.json", "check.svg", "chevron.svg", "LUCIDE_LICENSE.txt")]
datas += [(str(root / "assets/icon.png"), "assets"), (str(root / "assets/icons"), "assets/icons"), (str(root / "assets/help"), "assets/help")]
datas += [(str(f), "studio") for f in (root / "dist").glob("vfx_tracking_studio-*.zip")]
datas += [(str(root / f), ".") for f in ("LICENSE", "THIRD_PARTY_NOTICES.md")]
datas += [(str(root / "studio/ai/models.json"), "studio/ai"), (str(root / "studio/scene/kinds.json"), "studio/scene")]
datas += [(str(f), "studio/scene") for f in (root / "studio/scene").glob("*.onnx")]
for key, m in json.loads((root / "studio/ai/models.json").read_text(encoding="utf-8")).items():
    if m["included"] and not (light and m["task"] in ("kinds", "lens")):
        for f in m["files"]:
            datas.append((str(root / "assets/models" / key / f), f"assets/models/{key}"))
if light:
    mark = root / "build/light"
    mark.parent.mkdir(exist_ok=True)
    mark.write_text("This is the light edition.\n")
    datas.append((str(mark), "studio"))
binaries, hidden = [], []
for pkg in ("pycolmap", "imageio_ffmpeg", "_sounddevice_data", "onnxruntime", *([] if light else ["warp"])):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hidden += [x for x in h if not x.startswith(("onnxruntime.transformers", "onnxruntime.quantization", "onnxruntime.tools", "onnxruntime.training"))]
datas = [d for d in datas if not any(x in d[0].replace("\\", "/") for x in ("onnxruntime/transformers", "onnxruntime/quantization", "onnxruntime/tools"))]
site = Path(sys.prefix) / ("Lib/site-packages" if sys.platform == "win32" else f"lib/python3.{sys.version_info[1]}/site-packages")
if not light:  # PyInstaller collects only lib*.so on Linux, and Warp calls its library warp.so.
    binaries += [(str(f), "warp/bin") for f in (site / "warp/bin").glob("*.so")]
datas += collect_data_files("kernels")
hidden += ["OpenEXR", "sounddevice", "_sounddevice", "scipy.signal", "scipy.sparse.csgraph._validation", "timeit", "studio.jobs.worker", "studio.diagnostics.benchmark"]
onnx = "onnxruntime-directml" if sys.platform == "win32" else "onnxruntime-webgpu"
for pkg in ("numpy", "opencv-python-headless", "pycolmap", "scipy", "av", "pyside6-essentials", "openexr", "imageio-ffmpeg", onnx):
    datas += copy_metadata(pkg)

a = Analysis([str(root / "studio/__main__.py")], pathex=[str(root)], datas=datas, binaries=binaries, hiddenimports=hidden,
             excludes=["tkinter", "matplotlib", "IPython", "pytest", "torch", "transformers", "onnx", "sympy", *(["warp"] if light else [])], noarchive=False,
             # Warp compiles kernels from their source text, so this module must exist as a file.
             module_collection_mode={"studio.gpu.klt_kernels": "py", "warp": "py"})
icon = {"win32": str(root / "assets/icon.ico"), "darwin": str(root / "assets/icon.icns")}.get(sys.platform)
exe = EXE(PYZ(a.pure), a.scripts, [], exclude_binaries=True, name=name, console=False, icon=icon)
files = COLLECT(exe, a.binaries, a.datas, name=name)
if sys.platform == "darwin":
    BUNDLE(files, name=f"{name}.app", icon=icon, bundle_identifier="io.github.chakradebest.vfxstudio" + (".light" if light else ""), version=version,
           info_plist={"NSHighResolutionCapable": True, "LSMinimumSystemVersion": "15.0", "NSRequiresAquaSystemAppearance": False})
