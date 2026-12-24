# Installation

**Needs:** Windows 10 or 11, 8 GB memory (16 recommended), FFmpeg 6 or later. An NVIDIA GPU with 6 GB or more is recommended, not
required. Blender 4.2 LTS or later.

```powershell
winget install astral-sh.uv Gyan.FFmpeg
```
```powershell
uv sync --extra ai --extra gpu
```

| Variant | Command | Without it |
|---|---|---|
| Everything | `uv sync --extra ai --extra gpu` | |
| No AI | `uv sync --extra gpu` | Masks use the classic engine, depth is unavailable |
| CPU only | `uv sync` | Corner detection runs on the CPU, about four times slower |

Start with `Start VFX Studio.cmd`, or `uv run vfx-studio`. The same pipeline is available as `uv run vfx-studio-cli --help`.

**Blender add-on:** `uv run python scripts/build_addon.py` writes `dist/vfx_tracking_studio-0.1.0.zip`. In Blender choose Edit,
Preferences, Add-ons, the arrow at the top right, Install from Disk.

**Stored data:** models, logs, settings and recent projects in `%USERPROFILE%\.ai-vfx-studio` (change with `VFX_STUDIO_HOME`).
Compiled GPU kernels in `%LOCALAPPDATA%\NVIDIA\warp`. Everything about a shot is in its `.vfxproj` folder.

**Uninstall:** delete this folder and `%USERPROFILE%\.ai-vfx-studio`.
