# Development

```powershell
uv sync --extra ai --extra gpu
```
```powershell
uv run pytest tests/unit
```
```powershell
uv run pytest -n 4 tests/integration/test_media.py tests/integration/test_solver.py
```
```powershell
uv run pytest tests/integration/test_app.py tests/integration/test_workflow.py
```
```powershell
uv run pytest tests/blender
```

Synthetic clips are rendered once into `tests/_out`. Tests that need a GPU, models or Blender skip themselves when those are missing. Set
`VFX_STUDIO_BLENDER` to one or more Blender programs to choose versions. `uv run ruff check .` must be clean.

**Rules**

- Long work goes into `jobs/services.py` as `(project, params, ctx) -> dict`. Call `ctx.check()` often, report only measured progress.
- Only the window's process writes `project.json`.
- Raise `StudioError` with a hint for anything a user can act on.
- Colors come from `app/theme.py`.
- After changing `studio/schemas/exchange.py`, run `scripts/build_addon.py`. A breaking format change needs a new version and a migration.
- When tracking results change, raise `ALGO` in `tracking/pipeline.py`.
- Start FFmpeg only through `media/ffmpeg.py`: a child that inherits the worker's stdin deadlocks on Windows.

**Scripts:** `benchmark.py` (writes `docs/benchmarks/results.json`), `make_example.py`, `build_addon.py`,
`make_tutorial.py` (records the tutorial in Help from the real app and Blender; run `app`, `blender`, `tutorial_render.py`, `join`).

## Release

GitHub Actions (`.github/workflows/build.yml`) tests every push on Windows, macOS and Linux, packages the app, and runs a whole project
through each package. Pushing a tag such as `v0.1.0` also publishes the files with `docs/release-notes.md`.

To package by hand, use the CPU build of PyTorch, in an environment of its own:

```powershell
uv sync --extra gpu --extra ai-cpu
```
```powershell
uv run --no-sync python scripts/build_addon.py
```
```powershell
uv run --no-sync python scripts/gpu_runtime.py
```
```powershell
uv run --no-sync pyinstaller scripts/vfx_studio.spec --noconfirm
```
```powershell
uv run --no-sync python scripts/check_package.py --models
```

The installers come from `packaging/windows.iss` (Inno Setup) and `packaging/linux_deb.sh`. The version stands in `pyproject.toml` and
`studio/__init__.py`.

The builds contain GPL parts of FFmpeg (x264, x265), so they are GPL. The NVIDIA build of PyTorch contains proprietary libraries and is
therefore never bundled; the app offers it as a download.
