# Dependencies

| Package | Version | License | Needs | Limits | If it had to be replaced |
|---|---|---|---|---|---|
| pycolmap | 4.2.1 | BSD-3 | CPU | Windows wheel has no CUDA | Our own bundle adjustment on pyceres |
| opencv-python-headless | 5.1.0 | Apache-2.0 | CPU | Wheel has no CUDA | `gpu/klt_kernels.py` for flow |
| PyAV | 19.1 | BSD-3, bundles FFmpeg | CPU | | FFmpeg through a pipe |
| FFmpeg | 5.1 or later installed, else the copy in imageio-ffmpeg 0.8 | GPL | NVDEC, D3D11, VideoToolbox, VA-API optional | Package | Any FFmpeg build |
| PySide6 Essentials | 6.12 | LGPL-3.0 | | | PyQt6 (GPL) |
| PyTorch | 2.16 + CUDA 13.2 | BSD-3 | Optional, NVIDIA for speed | 3 GB download | ONNX Runtime |
| Transformers | 5.27 | Apache-2.0 | PyTorch | API changes between major versions | SAM 2's own package |
| Warp | 1.20 | Apache-2.0 | Optional, NVIDIA | First use compiles for 3 s | CPU corner detection |
| OpenEXR | 3.5 | BSD-3 | | | OpenImageIO |
| NumPy, SciPy | 2.5, 1.18 | BSD-3 | | | None |

All had a release in 2026. The lock file is `uv.lock`.

python-sounddevice 0.5 (MIT, with PortAudio) plays the interface sounds. Without it, or without a sound device, the studio is silent.
