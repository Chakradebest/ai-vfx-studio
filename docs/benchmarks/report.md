# Benchmark report, 2026-12-23

Machine: [environment.md](../environment.md). Input: generated 3840 × 2160 HEVC at 240 fps and 120 Mbit/s, 480 frames, *Balanced* quality.
Raw data with all versions: [results.json](results.json). Repeat with `uv run python scripts/benchmark.py`.

| Stage | Result |
|---|---|
| Decode and scale, GPU | 370 frames/s |
| Decode and scale, CPU | 156 frames/s |
| Feature detection, CPU / GPU | 10.4 / 2.8 ms per frame |
| Feature matching (optical flow), CPU | 5.3 ms per tracked frame |
| **Tracking, everything included** | **355 source frames/s** (every 4th frame is tracked, the rest interpolated and checked) |
| Reconstruction | 3.6 s |
| Bundle adjustment | 1.0 s |
| Pose of every frame | 2.0 s |
| **Track and solve, 480 frames** | **13.2 s** |
| Depth estimation | 44 frames/s, 3.4 GB video memory |
| Mask propagation, SAM 2.1 Small | 40 source frames/s (every 4th frame) |
| Export with masks and depth | 32 frames/s |
| Peak memory / video memory | 2.7 GB / 5.5 GB |
| Accuracy of this solve | focal length 0.11%, position 0.02% of the path |

**Long shot** (960 × 540, 240 fps, 9,600 frames, 483 keyframes): tracking 22 s, solving 97 s, 0.7 GB for solving.

**Ten minutes of 4K 240 fps (144,000 frames)** was not run. From the measured rates: about 7 minutes of tracking, plus solving, which grows with
camera movement. Depth would take close to an hour and masks about an hour, so set a range first. Numbers vary by 10 to 25% between runs with
temperature and other programs.

## What measuring changed

| Finding | Change | Effect |
|---|---|---|
| Optical flow in PyTorch: 31 ms per frame, OpenCV 8 ms | Compiled Warp kernel, then CPU flow with GPU detection | Detection 4 times faster, flow not slowed down |
| In-between masks took two thirds of propagation | Distance fields computed once per pair at half size, in parallel | 12 to 40 frames/s |
| COLMAP refined the whole scene after every 10% of growth | Local refinement, one final adjustment | 30 to 7 s for 80 keyframes, same result |
| 483 keyframes did not finish in several minutes | Overlapping parts solved in parallel and joined | 97 s |
