# Benchmark report, 2026-12-23

Machine: [environment.md](../environment.md). Input: generated 3840 × 2160 HEVC at 240 fps and 120 Mbit/s, 480 frames, *Balanced* quality.
Raw data with all versions: [results.json](results.json). Repeat with `uv run python scripts/benchmark.py`.

| Stage | Result |
|---|---|
| Decode and scale, GPU | 387 frames/s |
| Decode and scale, CPU | 159 frames/s |
| **Tracking, everything included** | **217 source frames/s** (every 4th frame is tracked, the rest interpolated and checked) |
| Reconstruction, shutter measurement included | 4.4 s |
| Bundle adjustment | 1.9 s |
| Pose of every frame | 3.3 s |
| **Track and solve, 480 frames** | **18.6 s** |
| Depth estimation | 61 frames/s, 3.4 GB video memory |
| Mask propagation, SAM 2.1 Small | 36 source frames/s (every 4th frame) |
| Export with masks and depth | 30 frames/s |
| Peak memory of the engine | 2.6 GB |
| Accuracy of this solve | focal length 0.08%, position 0.02% of the path |

Another program used the GPU during this run, so expect somewhat better numbers on an idle machine. Tracking was 355 frames/s before drift correction
was added; real footage needs it.

**Real 4K drone clip** (30 fps, 2,755 frames, H.264 at 100 Mbit/s): tracking 32 s, solving 20 s.

**Long shot** (960 × 540, 240 fps, 9,600 frames, 483 keyframes, measured before drift correction): tracking 22 s, solving 97 s, 0.7 GB for solving.

**Ten minutes of 4K 240 fps (144,000 frames)** was not run. From the measured rates: about 11 minutes of tracking, plus solving, which grows with
camera movement. Depth would take close to an hour and masks about an hour, so set a range first. Numbers vary by 10 to 25% between runs with
temperature and other programs.

## What measuring changed

| Finding | Change | Effect |
|---|---|---|
| Optical flow in PyTorch: 31 ms per frame, OpenCV 8 ms | Compiled Warp kernel, then CPU flow with GPU detection | Detection 4 times faster, flow not slowed down |
| In-between masks took two thirds of propagation | Distance fields computed once per pair at half size, in parallel | 12 to 40 frames/s |
| COLMAP refined the whole scene after every 10% of growth | Local refinement, one final adjustment | 30 to 7 s for 80 keyframes, same result |
| 483 keyframes did not finish in several minutes | Overlapping parts solved in parallel and joined | 97 s |
| Drift correction on the CPU: 22 ms per tracked frame | The same steps as a Warp kernel | 6 ms, positions equal within 0.0001 px |
