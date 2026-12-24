# AI Motion Tracking & Blender VFX Studio

Turns a video into a 3D scene for Blender: solved camera, lens, point cloud, object masks and depth. Real objects in the
footage can then cover your 3D objects at the right moments. Everything runs on your own computer.

![A virtual object passes behind a real wall](docs/images/occlusion.jpg)

## Start

1. Install [uv](https://docs.astral.sh/uv/) and FFmpeg:
   ```powershell
   winget install astral-sh.uv Gyan.FFmpeg
   ```
2. Double-click **Start VFX Studio.cmd**. The first start downloads about 4 GB of components.
3. Optional: open **Diagnostics** and download *SAM 2.1 Small* and *Depth Anything V2 Small* (284 MB together).

## First shot

1. **New project from footage**, or drop a video into the window.
2. **Tracking** (Ctrl+3): press **Track and solve**.
3. **Masking** (Ctrl+5): click the object that should stand in front, press **Use this mask**, then **Propagate**.
4. **Export** (Ctrl+7): press **Export**.
5. In Blender 4.2 or later: Edit, Preferences, Add-ons, **Install from Disk**, choose `dist/vfx_tracking_studio-0.1.0.zip`.
   Then press N in the 3D view, open **VFX Studio**, choose **Import project** and select `scene.json`.
6. Add your 3D objects and render.

Try it without footage: `examples/courtyard/scene/scene.json` is a finished export.

## Documentation

[User guide](docs/user_guide/index.md) · [Installation](docs/installation.md) · [Troubleshooting](docs/troubleshooting.md) ·
[Verification report](docs/verification.md) · [Benchmarks](docs/benchmarks/report.md) · [Architecture](docs/architecture/overview.md) ·
[Scene format](docs/architecture/exchange-format.md) · [Development](docs/developer_guide/index.md)

## License

The Blender add-on is GPL-3.0-or-later. **No license has been chosen for the application yet**; until its owner adds one, all rights
are reserved. Components are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
