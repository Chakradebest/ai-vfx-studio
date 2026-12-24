# Project state

**Phase:** first usable release, 0.1.0. All nine phases implemented. Nothing committed to Git yet.

**Architecture:** Qt window + one worker process + Blender add-on, exchanging files. See `docs/architecture/overview.md`.

**Works and tested:** import, scrubbing, proxies, tracking, free / tripod / still / zoom solves, long shots in parts, track editing, areas, scene
alignment, masks (SAM 2.1 and classic), depth, export, add-on in Blender 4.2.16 and 5.0.1, cancel, resume, crash recovery, benchmark.

**Tests:** 117, all passing. Commands in `docs/developer_guide/index.md`. Results in `docs/verification.md`.

**Known limitations**
- Only generated footage has been tested.
- No loop closure, rolling shutter correction or dense reconstruction.
- One distance per mask layer and frame.
- Optical flow runs on the CPU by choice (measured); bundle adjustment runs on the CPU (pycolmap for Windows has no CUDA).
- Linux and non-NVIDIA systems untested.

**Next tasks**
1. Solve several real clips (phone, action camera, drone) and compare against Blender's own tracker.
2. Choose a license for the application.
3. Rolling shutter compensation, then loop closure.

**Decisions:** `docs/architecture/decisions.md`.
