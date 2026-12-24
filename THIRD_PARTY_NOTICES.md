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
| Sorty: themes, color math, glass optics, sounds (translated to Python) | Look and sound of the window | MIT, Copyright (c) 2026 Sorty contributors |
| AeroFlow: sky themes, measured glass tint | Look of the window | MIT, Copyright (c) 2026 AeroFlow contributors |
| Jack: look of buttons on glass | Look of the window | MIT, Copyright (c) 2026 The Jack project |
| python-sounddevice with PortAudio | Sound output | MIT |
| Lucide icons (56 icons, `studio/app/icons.json`) | Interface icons | ISC, text in `studio/app/LUCIDE_LICENSE.txt` |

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

## MIT license text for Sorty, AeroFlow and Jack

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to
deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright
notices and this permission notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT
WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
