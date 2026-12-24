# Third-party components

Used as unmodified packages. Versions are pinned in `uv.lock`.

| Component | Use | License |
|---|---|---|
| COLMAP / pycolmap (with Ceres Solver) | Reconstruction, bundle adjustment | BSD-3-Clause |
| OpenCV | Optical flow, image operations, GrabCut | Apache-2.0 |
| NumPy, SciPy | Math | BSD-3-Clause |
| PyAV | Scrubbing. Its wheels contain FFmpeg libraries | BSD-3-Clause; the FFmpeg libraries are GPL |
| FFmpeg program, through imageio-ffmpeg | Decoding, encoding | GPL-3.0-or-later (the wrapper is BSD-2-Clause) |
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

The application and the Blender add-on are GPL-3.0-or-later; see `LICENSE`.

## Packaged builds

The builds include FFmpeg twice: as libraries inside PyAV and as a program from imageio-ffmpeg. Both contain the GPL encoders x264 and x265.
Source code: [ffmpeg.org](https://ffmpeg.org/download.html), [x264](https://code.videolan.org/videolan/x264),
[x265](https://bitbucket.org/multicoreware/x265_git), build scripts in [pyav-ffmpeg](https://github.com/PyAV-Org/pyav-ffmpeg) and
[imageio-binaries](https://github.com/imageio/imageio-binaries). Qt source code: [download.qt.io](https://download.qt.io).

NVIDIA's CUDA libraries are not included. The app can download them on request from pytorch.org and pypi.org, under NVIDIA's license.
