# PyInstaller: uv run pyinstaller scripts/vfx_studio.spec --noconfirm
# Produces dist/VFX Studio/VFX Studio.exe. FFmpeg is not bundled because its license differs per build.
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, copy_metadata

root = Path(SPECPATH).parent
datas = [(str(root / "studio/app" / f), "studio/app") for f in ("icons.json", "check.svg", "chevron.svg", "LUCIDE_LICENSE.txt")]
datas += [(str(f), "studio") for f in (root / "dist").glob("vfx_tracking_studio-*.zip")]
datas += [(str(root / "THIRD_PARTY_NOTICES.md"), ".")]
binaries, hidden = [], []
for pkg in ("warp", "pycolmap"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hidden += h
# PyTorch keeps CUDA libraries in separate "nvidia" packages and loads several of them by name at run time.
site = Path(sys.prefix) / ("Lib/site-packages" if sys.platform == "win32" else f"lib/python3.{sys.version_info[1]}/site-packages")
binaries += [(str(f), str(f.parent.relative_to(site))) for f in (site / "nvidia").rglob("*.dll")]
datas += collect_data_files("kernels")
hidden += ["OpenEXR", "transformers.models.sam2", "transformers.models.sam2_video", "transformers.models.depth_anything", "transformers.models.dinov2",
           "transformers.models.sam2.modeling_sam2", "transformers.models.sam2.configuration_sam2",
           "transformers.models.sam2_video.modeling_sam2_video", "transformers.models.sam2_video.configuration_sam2_video",
           "transformers.models.depth_anything.modeling_depth_anything", "transformers.models.depth_anything.configuration_depth_anything",
           "transformers.models.dinov2.modeling_dinov2", "transformers.models.dinov2.configuration_dinov2",
           "scipy.sparse.csgraph._validation", "studio.jobs.worker", "studio.diagnostics.benchmark"]
for pkg in ("torch", "transformers", "tokenizers", "safetensors", "huggingface_hub", "numpy", "tqdm", "regex", "packaging", "filelock", "pyyaml",
            "opencv-python-headless", "pycolmap", "scipy", "av", "pyside6-essentials", "openexr"):
    datas += copy_metadata(pkg)

a = Analysis([str(root / "studio/__main__.py")], pathex=[str(root)], datas=datas, binaries=binaries, hiddenimports=hidden,
             excludes=["tkinter", "matplotlib", "IPython", "pytest", "tensorflow", "jax", "torchvision", "torchaudio"], noarchive=False,
             # Warp compiles kernels from their source text, so this module must exist as a file.
             module_collection_mode={"studio.gpu.klt_kernels": "py", "warp": "py"})
exe = EXE(PYZ(a.pure), a.scripts, [], exclude_binaries=True, name="VFX Studio", console=False)
COLLECT(exe, a.binaries, a.datas, name="VFX Studio")
