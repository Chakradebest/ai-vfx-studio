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
| ONNX Runtime, with DirectML on Windows | Runs the AI models | MIT; DirectML.dll: Microsoft software license, redistributable |
| NVIDIA Warp | GPU kernels | Apache-2.0 |
| OpenEXR | Depth and lens maps | BSD-3-Clause |
| psutil, nvidia-ml-py | Diagnostics | BSD-3-Clause |
| Sorty: themes, color math, sounds (translated to Python) | Look and sound of the window | MIT, Copyright (c) 2026 Sorty contributors |
| AeroFlow: sky themes | Look of the window | MIT, Copyright (c) 2026 AeroFlow contributors |
| python-sounddevice with PortAudio | Sound output | MIT |
| Lucide icons (56 icons, `studio/app/icons.json`) | Interface icons | ISC, text in `studio/app/LUCIDE_LICENSE.txt` |

## Models

Converted to ONNX with `scripts/export_models.py`; weights stored in half precision, otherwise unchanged.

| Model | Use | Comes with the app | License | Source |
|---|---|---|---|---|
| EdgeTAM | Masks | Yes | Apache-2.0 | huggingface.co/yonigozlan/EdgeTAM-hf, from github.com/facebookresearch/EdgeTAM |
| SAM 2.1 Tiny, Small, Base+ | Masks | Download | Apache-2.0 | huggingface.co/facebook |
| Depth Anything V2 Small | Depth | Yes | Apache-2.0 | huggingface.co/depth-anything |
| Depth Anything 3 Small | Lens estimate | Yes, not in Light | Apache-2.0 | huggingface.co/depth-anything/DA3-SMALL |
| UPerNet with ConvNeXt Tiny, trained on ADE20K | Names of objects | Yes, download in Light | MIT | huggingface.co/openmmlab/upernet-convnext-tiny |

Larger Depth Anything models are licensed for non-commercial use and are not offered. The Apache License 2.0 is at
[apache.org/licenses/LICENSE-2.0](https://www.apache.org/licenses/LICENSE-2.0).

The application and the Blender add-on are GPL-3.0-or-later; see `LICENSE`.

## Packaged builds

The builds include FFmpeg twice: as libraries inside PyAV and as a program from imageio-ffmpeg. Both contain the GPL encoders x264 and x265.
Source code: [ffmpeg.org](https://ffmpeg.org/download.html), [x264](https://code.videolan.org/videolan/x264),
[x265](https://bitbucket.org/multicoreware/x265_git), build scripts in [pyav-ffmpeg](https://github.com/PyAV-Org/pyav-ffmpeg) and
[imageio-binaries](https://github.com/imageio/imageio-binaries). Qt source code: [download.qt.io](https://download.qt.io).

## MIT license text for Sorty and AeroFlow

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to
deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright
notices and this permission notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT
WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
