# Decisions

Made 2026-12-23 on the machine described in `docs/environment.md`.

1. **Python with Qt (PySide6 Essentials).** The heavy work is already native (COLMAP, OpenCV, FFmpeg, CUDA), and a web shell
   would add a copy of every frame. No C++ of our own: profiling found no Python bottleneck left that would justify it.
2. **COLMAP for reconstruction, our own tracker in front.** Video gives long, precise tracks that are better than matching
   descriptors between frames. pycolmap's Windows wheels run bundle adjustment on the CPU, which takes about a second here.
3. **GPU use follows measurements.** Decoding, scaling, corner detection, depth and SAM run on the GPU. Optical flow stays on
   the CPU: a PyTorch version was four times slower than OpenCV, and a compiled Warp kernel only drew level with 24 cores.
   The all-GPU path is chosen on machines with fewer than eight cores.
4. **CUDA first, CPU as fallback.** Vulkan and DirectML were considered. DirectML's runtime is no longer developed and
   neither runs SAM's video memory without extra work. On AMD and Intel GPUs, decoding uses D3D11 and the rest the CPU.
5. **SAM 2.1 and Depth Anything V2 Small.** Both are Apache-2.0 and run locally. A classic mask engine works without downloads.
6. **Relative depth, scaled by the solve.** Monocular depth has no units. Fitting it to solved points puts it in the scene and
   gives a measured error, which a "metric" model would not.
7. **Mask layers carry a distance.** Covering CG wherever a mask is white puts objects in front of a wall behind it. Each
   layer therefore gets a per-frame distance from the solved points inside it, and Blender compares it with the render's depth.
8. **Undistorted plates.** Blender cameras have no lens distortion, so footage, masks and depth are undistorted on export,
   and ST maps are written for putting the distortion back.
9. **Separate worker process.** Native crashes and GPU memory cannot take the window down, and cancel always works.
10. **SHA-256 of three 1 MiB pieces plus the size** identifies footage. Hashing a 60 GB file would take longer than tracking it.
11. **Analytics:** none. PostHog was optional and nothing in the application needs it.
