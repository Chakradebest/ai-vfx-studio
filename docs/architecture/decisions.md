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
11. **Drift correction by first appearance.** On real footage, frame-to-frame flow drifted by about a pixel over 80 frames. Every point is aligned
   again with its patch from its first frame, with an affine warp. Points that changed too much get a new id instead of a wrong position.
12. **Rolling shutter from the tracks.** Points are shifted along their own tracks to the time of the middle row. The readout time with the lowest
   solve error wins, and only a clear gain is accepted. This needs no motion model. The footage keeps its skew, so by default each frame's camera is
   finally fitted to the picture as filmed. That lowers the visible slip (median 1.4 to 0.9 px on the desk shot) and costs some accuracy of the path.
13. **Lens center only when proven.** It is refined when it moves by more than four standard deviations; on weak footage it would absorb noise.
14. **GPL-3.0-or-later.** The add-on must be GPL, and the builds contain GPL parts of FFmpeg. One license for everything is simplest.
15. **NVIDIA libraries are a separate download.** They are proprietary and over 2 GB, so the builds contain the CPU version of PyTorch.
16. **The floor is the level plane with nothing beneath it.** Counting points alone failed when little floor was in view and preferred roofs from the air.
   Up comes from the cameras' right axes, which stay level however far the camera looks down.
17. **Clicking places objects.** A wrong distance looks exactly like bad tracking. The add-on therefore finds the surface under a click: the known floor,
   unless tracked points of something nearer explain the click better. All surfaces around the click are compared, and a nearer one whose points enclose it
   hides those behind. When a second surface is nearly as likely, the answer is marked unsure.
18. **Analytics:** none. PostHog was optional and nothing in the application needs it.
19. **ONNX Runtime instead of PyTorch.** The packaged app ran AI on the CPU unless the user found and started a 2.3 GB download, and only NVIDIA cards worked. ONNX Runtime
    with DirectML or WebGPU is about 25 MB, comes with the app and uses every graphics card. Default DirectML picks the first adapter, which on laptops is the slow one, so
    the high-performance adapter is asked for.
20. **A graphics card must prove itself.** Drivers differ. At first use, answer and speed are compared with the CPU, and the verdict is kept until card or driver change.
21. **EdgeTAM is the default for masks.** On a 4K drone clip it agreed with SAM 2.1 Small and Base+ about as well (IoU 0.92 to 0.93) as those agree with each other (0.93 to 0.94), at
    a sixth of the time. SAM 2.1 stays available.
22. **Stereo first, AI depth second.** The scene model measures distances between views with a plane sweep that has no trained weights. AI depth only guides it on plain surfaces and fills
    gaps, bent to fit the measurements around it.
23. **The model's estimate of the lens never overrides the solve.** On realistic clips it was 3 to 6% off, on abstract test rooms up to 50%.
24. **No glass.** It made the window take its colors from the footage, so themes seemed to do nothing, and it cost time on every frame.
