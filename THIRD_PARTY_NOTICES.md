# Third-party components

Used as unmodified packages. Versions are pinned in `uv.lock`.

| Component | Use | License |
|---|---|---|
| COLMAP / pycolmap (with Ceres Solver) | Reconstruction, bundle adjustment | BSD-3-Clause |
| OpenCV | Optical flow, image operations, GrabCut | Apache-2.0 |
| NumPy, SciPy | Math | BSD-3-Clause |
| PyAV | Scrubbing. Its wheels contain FFmpeg libraries | BSD-3-Clause; the FFmpeg libraries are LGPL or GPL |
| FFmpeg (separate program, not included) | Decoding, encoding | LGPL-2.1+ or GPL-2+, depending on the build |
| Qt for Python (PySide6 Essentials) | Interface | LGPL-3.0 |
| PyTorch | AI inference | BSD-3-Clause and others |
| Transformers, safetensors | Model code and loading | Apache-2.0 |
| NVIDIA Warp | GPU kernels | Apache-2.0 |
| OpenEXR | Depth and lens maps | BSD-3-Clause |
| psutil, nvidia-ml-py | Diagnostics | BSD-3-Clause |
| Lucide icons (54 icons, `studio/app/icons.json`) | Interface icons | ISC, text in `studio/app/LUCIDE_LICENSE.txt` |

## Models, downloaded only on request

| Model | License | Source |
|---|---|---|
| SAM 2.1 Tiny, Small, Base+ | Apache-2.0 | huggingface.co/facebook |
| Depth Anything V2 Small | Apache-2.0 | huggingface.co/depth-anything |

The larger Depth Anything V2 models are licensed for non-commercial use and are not offered. The small metric variants
state no license on their model pages, so they are not offered either.

The Blender add-on is GPL-3.0-or-later, as Blender requires for add-ons that use its Python API.

**Before you distribute a packaged build:** check the FFmpeg libraries inside PyAV. If they are a GPL build, the packaged
application as a whole must follow the GPL.
