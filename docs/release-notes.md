**Objects that stay put.** A new test measures what matters most: whether a still object keeps standing on its spot in the finished pictures. It found that the
floor was often a little off, and silently guessed when it could not be seen, which made objects slide.

- **Better floor detection.** On generated shots where the floor is in view, still objects now stay within a fraction of a pixel. When no floor can be found,
  the app and the add-on say so.
- **Place on footage**, new in the Blender add-on: click a spot in your video and the object stands on the real surface there, at the right distance.
  Right beside an edge it can be unclear which surface you mean. The add-on then tells you.
- **Add shadow on the ground**, also new: the object casts its shadow on the footage.
- **Sensible size for drone shots.** The scene is no longer scaled as if the drone were held at 1.6 m.
- **New tutorial** in Help. Its objects stand still, so you can see that they are locked.

**Install the add-on again** (Help, *Install add-on in Blender*) to get the new tools, and solve older projects again for the better floor.

**Download**
- **Windows 10 or 11:** `VFX-Studio-Windows-Setup.exe`. Run it, then find *VFX Studio* in the Start menu. No administrator rights needed.
- **macOS 15 or later, Apple silicon:** `VFX-Studio-macOS-AppleSilicon.dmg`. Drag the app to Applications.
- **Ubuntu 22.04, Debian 12 or later:** `VFX-Studio-Linux-x64.deb`. Run `sudo apt install ./VFX-Studio-Linux-x64.deb`.
- **Blender 4.2 or later:** `vfx_tracking_studio-0.2.0.zip`. The app can install it: Export, *Install add-on in Blender*.
- **Without installing:** `VFX-Studio-Windows-Portable.zip`, or `VFX-Studio-Linux-x64.tar.gz` for other Linux systems.

The builds are not signed, so the first start shows a warning. Windows: More info, Run anyway. macOS: System Settings, Privacy & Security, Open Anyway.

AI masks and depth need two models (284 MB), downloaded in Diagnostics. On Windows with an NVIDIA GPU, *NVIDIA GPU support for AI* there makes them much
faster (2.3 GB).

**Known limits:** tested on real handheld footage and a 4K drone flight, not yet on phone or action camera clips. No
AMD or Intel GPU was tested. Very long walks can drift. See the [verification report](https://github.com/Chakradebest/ai-vfx-studio/blob/main/docs/verification.md).

Licensed under GPL-3.0-or-later. Checksums are in `SHA256SUMS.txt`.
