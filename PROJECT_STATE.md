# Project state

**Phase:** first usable release, 0.1.0. All nine phases implemented. Public at github.com/Chakradebest/ai-vfx-studio.

**Architecture:** Qt window + one worker process + Blender add-on, exchanging files. See `docs/architecture/overview.md`.

**Works and tested:** import, scrubbing, proxies, tracking, free / tripod / still / zoom solves, long shots in parts, track editing, areas, scene
alignment, masks (SAM 2.1 and classic), depth, export, add-on in Blender 4.2.16 and 5.0.1, cancel, resume, crash recovery, benchmark.

**Tests:** run on Windows, macOS and Linux for every push. Commands in `docs/developer_guide/index.md`. Results in `docs/verification.md`.

**Known limitations**
- Real footage was tested at 640 × 480 only. Phones, drones and action cameras are untested.
- No loop closure or dense reconstruction.
- One distance per mask layer and frame.
- Optical flow runs on the CPU by choice (measured); bundle adjustment runs on the CPU (pycolmap for Windows has no CUDA).
- AMD and Intel GPUs untested. Macs tested only as virtual machines at GitHub.

**Next tasks**
1. Solve clips from a phone, an action camera and a drone, and compare with Blender's own tracker.
2. Loop closure.
3. Sign the Windows and macOS builds.

**Decisions:** `docs/architecture/decisions.md`.
