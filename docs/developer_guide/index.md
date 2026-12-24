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
`VFX_STUDIO_BLENDER` to one or more `blender.exe` paths to choose versions. `uv run ruff check .` must be clean.

**Rules**

- Long work goes into `jobs/services.py` as `(project, params, ctx) -> dict`. Call `ctx.check()` often, report only measured progress.
- Only the window's process writes `project.json`.
- Raise `StudioError` with a hint for anything a user can act on.
- Colors come from `app/theme.py`.
- After changing `studio/schemas/exchange.py`, run `scripts/build_addon.py`. A breaking format change needs a new version and a migration.
- When tracking results change, raise `ALGO` in `tracking/pipeline.py`.
- Start FFmpeg only through `media/ffmpeg.py`: a child that inherits the worker's stdin deadlocks on Windows.

**Scripts:** `benchmark.py` (writes `docs/benchmarks/results.json`), `make_example.py`, `build_addon.py`.

## Release

```powershell
uv run python scripts/build_addon.py
```
```powershell
uv run pyinstaller scripts/vfx_studio.spec --noconfirm
```

The result is `dist/VFX Studio/`, several GB because of PyTorch. FFmpeg must be installed separately. Read the FFmpeg note in
`THIRD_PARTY_NOTICES.md` before distributing it. The build is not signed, so Windows SmartScreen will warn.
