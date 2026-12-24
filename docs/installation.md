# Installation

The simplest way is a [ready-made build](https://github.com/Chakradebest/ai-vfx-studio/releases/latest); the README explains it. This page
covers running from source.

**Needs:** 8 GB memory (16 recommended), and one of: Windows 10 or 11 (x64), macOS 15 or later on Apple silicon, 64-bit Linux with glibc
2.28 or later. Blender 4.2 LTS or later. An NVIDIA GPU with 6 GB or more makes AI masks and depth much faster; it is not required.

1. Install [uv](https://docs.astral.sh/uv/).
2. Start `Start VFX Studio.cmd` on Windows, or `./start-vfx-studio.sh` on macOS and Linux. The first start installs everything.

On Windows, `powershell -ExecutionPolicy Bypass -File scripts\add_to_start_menu.ps1` adds it to the Start menu.

Or by hand:

| Variant | Command | Notes |
|---|---|---|
| Everything | `uv sync --extra ai --extra gpu` | About 4 GB on Windows and Linux because of the NVIDIA libraries |
| Everything, no NVIDIA GPU | `uv sync --extra ai-cpu --extra gpu` | Much smaller |
| No AI | `uv sync --extra gpu` | Masks use the classic engine, depth is unavailable |

Then `uv run vfx-studio`. The same pipeline is available as `uv run vfx-studio-cli --help`.

**Linux:** Qt needs a few system libraries. On Ubuntu and Debian: `sudo apt install libegl1 libopengl0 libxkbcommon-x11-0 libxcb-cursor0`. Sounds need `libportaudio2`.

**FFmpeg:** version 5.1 or later is used when it is installed, because it often supports more hardware. Otherwise the studio uses its own copy.

**What runs where**

| | NVIDIA (Windows, Linux) | Apple silicon | Other |
|---|---|---|---|
| Video decoding | GPU | GPU | GPU through D3D11 or VA-API when available, otherwise CPU |
| Tracking | CPU, with corner detection on the GPU | CPU | CPU |
| Camera solve | CPU | CPU | CPU |
| AI masks and depth | GPU | GPU (Metal) | CPU, slow |

**Blender add-on:** `uv run python scripts/build_addon.py` writes `dist/vfx_tracking_studio-0.2.0.zip`. Then use the button in Export, or in
Blender Edit, Preferences, Add-ons, Install from Disk.

**Stored data:** models, logs, settings and recent projects in `.ai-vfx-studio` in your home folder (change with `VFX_STUDIO_HOME`).
Everything about a shot is in its `.vfxproj` folder.

**Uninstall:** Windows: Settings, Apps. macOS: move the app to the Trash. Linux: `sudo apt remove vfx-studio`. From source: delete the folder. Then
delete `.ai-vfx-studio` in your home folder if you also want the models, settings and logs gone. Your projects are never touched.
