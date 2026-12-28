# Project state

**Phase:** released, 0.2.1. All nine phases implemented, plus scene reconstruction and a light edition. Public at github.com/Chakradebest/ai-vfx-studio.

**Architecture:** Qt window + one worker process + Blender add-on, exchanging files. See `docs/architecture/overview.md`.

**Works and tested:** import, scrubbing, proxies, tracking, free / tripod / still / zoom solves, long shots in parts, track editing, areas, scene
alignment, masks (EdgeTAM, SAM 2.1 and without AI), depth, scene model with named objects and map, export, add-on in Blender 4.2.16 and 5.0.1, cancel, resume, crash recovery, benchmark.

**Tests:** run on Windows, macOS and Linux for every push. Commands in `docs/developer_guide/index.md`. Results in `docs/verification.md`.

**Known limitations**
- Real footage tested: seven handheld shots at 640 × 480 and one 4K drone flight. Phones and action cameras are untested.
- No loop closure.
- Masks of objects without a scene model and with few tracked points use one distance per frame.
- Optical flow runs on the CPU by choice (measured); bundle adjustment runs on the CPU (pycolmap for Windows has no CUDA).
- AMD GPUs and Linux GPUs untested. AI was tested on one Intel and one NVIDIA GPU. Macs tested only as virtual machines at GitHub.
- Names of scene objects are guesses. Moving things are not part of the scene model.

**Next tasks**
1. Solve clips from a phone and an action camera, and compare with Blender's own tracker.
2. Loop closure.
3. Sign the Windows and macOS builds.

**Decisions:** `docs/architecture/decisions.md`.
