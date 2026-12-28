# Architecture

One desktop application, one worker process, one Blender add-on. They exchange files, not network calls.

```
 studio.app (Qt window)  --- JSON lines over a pipe --->  studio.jobs.worker (one job at a time)
        |  owns project.json                                     |  writes derived data only
        +------------------------ project folder ---------------+
                                        |
                                   export folder  --->  blender_addon/vfx_tracking_studio
```

| Package | Responsibility |
|---|---|
| `core` | Camera model, transforms, errors. No I/O |
| `media` | Probe, frame index, streaming decode, scrubbing, proxies, image files |
| `tracking` | Optical flow, track storage, keyframes, solver orchestration |
| `calibration` | Batched pose refinement, tripod solver |
| `reconstruction` | Scene alignment, point cloud |
| `depth`, `segmentation` | AI engines, propagation, alignment of depth to the solve |
| `compositing` | Mask finishing, layer distance, occluder fitting |
| `export`, `schemas` | Scene folder and its validator (shared with the add-on) |
| `gpu` | Warp kernels, model registry, hardware monitor |
| `jobs` | Services, worker, progress and cancellation |
| `storage` | Project file, fingerprints, atomic writes |
| `diagnostics` | Synthetic ground truth, benchmark, environment report |
| `app` | Window, viewer, timeline, 3D view, panels |

## How a solve works

1. FFmpeg decodes on the GPU, scales there, and only small gray images reach main memory. The queue holds 16 frames.
2. Points are found on a grid, followed with pyramidal Lucas-Kanade in both directions, and kept only when both agree.
   High frame rate footage is tracked near 60 fps; the frames in between are handled in step 7.
3. Cuts are detected from lost tracks and a changed histogram.
4. Keyframes are chosen by image motion, preferring sharp frames.
5. A homography and a fundamental matrix are compared on keyframe pairs. If one homography explains everything and a pure
   rotation fits to tracking noise, the shot is solved as a tripod shot.
6. Otherwise COLMAP verifies pairs and reconstructs incrementally, followed by a robust bundle adjustment. When the lens is
   implausible or weakly constrained, the scene is refitted at 13 fixed focal lengths. The error curve gives the best value
   and the range that fits equally well, and that range is reported.
7. Every tracked frame is refined against the points in one batch. Skipped frames are interpolated in real time (spline over
   rotations, cubic over positions). Each solved frame is also predicted from its neighbors; where that misses by more than
   0.75 px at 1080p, the skipped frames are decoded and solved too.

## Caching and resuming

A result is stored under a hash of the source fingerprint, the range and every setting that affects it. Tracking saves a
checkpoint every 240 tracked frames, depth and masks save every frame. Stopping a job and starting it again continues there.
Masks also restart when an approved frame changes.

## Adding a model

Convert it with `scripts/export_models.py`, add it to `ai/models.json` with size and checksum, and upload it to the `models-1` release. A mask engine needs `predict`, `start`, `seed` and `step`
(see `segmentation/classic.py`, the smallest example).

## Linux

Nothing outside `app/main.py` (title bar color) and `gpu/monitor.py` (CPU name) is specific to Windows, and both have a
fallback. FFmpeg's `vaapi` path is detected but not used yet. **Linux has not been tested.**
