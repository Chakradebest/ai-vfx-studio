# AI Motion Tracking & Blender VFX Studio

[![Test and build](https://github.com/Chakradebest/ai-vfx-studio/actions/workflows/build.yml/badge.svg)](https://github.com/Chakradebest/ai-vfx-studio/actions/workflows/build.yml)

Turns a video into a 3D scene for Blender: solved camera, lens, object masks, depth, and a **3D model of the whole place in which every
object is separate and named**. Your 3D objects stand in the real place: covered by real things, lit by the real sun, casting shadows on real walls,
riding on things that move and knocked over by them. Everything runs on your own computer, on any graphics card. Free and open source.

![A virtual object passes behind a real wall](docs/images/occlusion.jpg)

![The Tracking page](docs/images/tracking.png)

![The Scene page: a 3D model of the place, split into named objects](docs/images/scene.png)

![The same place as a map](docs/images/map.png)

## Download

Get the file for your system from the [latest release](https://github.com/Chakradebest/ai-vfx-studio/releases/latest). FFmpeg is included.

| System | VFX Studio | VFX Studio Light | Start |
|---|---|---|---|
| Windows 10 or 11 | `VFX-Studio-Windows-Setup.exe` | `VFX-Studio-Light-Windows-Setup.exe` | Run it, then find it in the Start menu |
| macOS 15 or later, Apple silicon | `VFX-Studio-macOS-AppleSilicon.dmg` | `VFX-Studio-Light-macOS-AppleSilicon.dmg` | Drag the app to Applications, open it |
| Ubuntu 22.04, Debian 12 or later | `VFX-Studio-Linux-x64.deb` | `VFX-Studio-Light-Linux-x64.deb` | `sudo apt install ./<file>`, then find it in the app menu |
| Other Linux, x86-64 | `VFX-Studio-Linux-x64.tar.gz` | `VFX-Studio-Light-Linux-x64.tar.gz` | Extract, run the program inside |
| Windows, without installing | `VFX-Studio-Windows-Portable.zip` | | Extract everything, open `VFX Studio.exe` |

**Which one?** *Light* is for laptops without a graphics card of their own. It is a smaller download, starts with faster settings, and makes a small copy of 4K
footage for smooth playback. It has the same features and opens the same projects. The model that names objects is a download there (119 MB, in *System*).

The AI models come with the app, and use the graphics card by themselves: NVIDIA, AMD or Intel on Windows, Apple's on a Mac, and through Vulkan on Linux.

The builds are not signed, so the first start shows a warning. **Windows:** More info, Run anyway. **macOS:** System Settings, Privacy &
Security, Open Anyway.

To run from source instead, see [Installation](docs/installation.md).

## Blender add-on

In the studio, open **Export** and press **Install add-on in Blender**. Or download `vfx_tracking_studio-0.4.0.zip` from the release and use
Edit, Preferences, Add-ons, **Install from Disk**. It needs Blender 4.2 or later.

## Tutorial

Open **Help** in the app for a video with chapters, from a clip to the finished shot in Blender. It is also in this repository:
[assets/help/tutorial.mp4](assets/help/tutorial.mp4).

## First shot

1. **New project from footage**, or drop a video into the window.
2. **Tracking**: press **Track and solve**.
3. **Scene**: press **Build scene** for a 3D model of the place, if you want one.
4. **Masking**: click the object that should stand in front, press **Use this mask**, then **Propagate**.
5. **Export**: press **Export**.
6. In Blender, press N in the 3D view, open **VFX Studio**, choose **Import project** and select `scene.json`.
7. Choose a shape, press **Add with a click** and click where it goes. Then **Match light and shadows**, and **Render video**.

Or start in Blender: drag a video into the 3D view, and the studio does steps 1 to 5 in the background.

Try it without footage: `examples/courtyard/scene/scene.json` in this repository is a finished export.

## How fast is it?

A 92 second 4K clip (2,755 frames) on a laptop with an RTX 5080: camera solve about 70 to 90 s, a mask through the whole clip 68 s, depth 79 s, a 3D model with about 280 separate
objects 3 min. On the Intel graphics of the same laptop, one mask takes about 0.2 s per frame. More in the [verification report](docs/verification.md).

## How accurate is it?

On real handheld footage with a measured camera path, the solved path was within 7 to 19 mm (RMS) over 1 to 4 m of movement, without
any lens information. With the *true camera path* setting it was within 3 to 13 mm. See the [verification report](docs/verification.md) for every shot and for what has not been tested.

![A marker placed in Blender stays on a book in handheld footage](docs/images/real-footage.jpg)

*Footage: TUM RGB-D benchmark, J. Sturm et al., CC BY 4.0.*

## Documentation

[User guide](docs/user_guide/index.md) · [Installation](docs/installation.md) · [Troubleshooting](docs/troubleshooting.md) ·
[Verification report](docs/verification.md) · [Benchmarks](docs/benchmarks/report.md) · [Architecture](docs/architecture/overview.md) ·
[Scene format](docs/architecture/exchange-format.md) · [Development](docs/developer_guide/index.md) · [Contributing](CONTRIBUTING.md)

## License

[GPL-3.0-or-later](LICENSE), for the application and the Blender add-on. Components are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
