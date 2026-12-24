**New: Help.** A video tutorial inside the app, recorded from the real app and Blender, takes you from a clip to a finished shot in less than two minutes. The
Help tab also has the steps, the Blender add-on with its install button, and answers to common problems.

VFX Studio turns a video into a camera-tracked 3D scene for Blender, with masks and depth, so real objects can cover your 3D objects. Everything runs on your
own computer. Tracking and the add-on are unchanged from 0.1.1.

**Download**
- **Windows 10 or 11:** `VFX-Studio-Windows-Setup.exe`. Run it, then find *VFX Studio* in the Start menu. No administrator rights needed.
- **macOS 15 or later, Apple silicon:** `VFX-Studio-macOS-AppleSilicon.dmg`. Drag the app to Applications.
- **Ubuntu 22.04, Debian 12 or later:** `VFX-Studio-Linux-x64.deb`. Run `sudo apt install ./VFX-Studio-Linux-x64.deb`.
- **Blender 4.2 or later:** `vfx_tracking_studio-0.1.0.zip`. The app can install it: Export, *Install add-on in Blender*.
- **Without installing:** `VFX-Studio-Windows-Portable.zip`, or `VFX-Studio-Linux-x64.tar.gz` for other Linux systems.

The builds are not signed, so the first start shows a warning. Windows: More info, Run anyway. macOS: System Settings, Privacy & Security, Open Anyway.

AI masks and depth need two models (284 MB), downloaded in Diagnostics. On Windows with an NVIDIA GPU, *NVIDIA GPU support for AI* there makes them much
faster (2.3 GB).

**Known limits:** tested on real handheld footage and a 4K drone flight, not yet on phone or action camera clips. No
AMD or Intel GPU was tested. Very long walks can drift. See the [verification report](https://github.com/Chakradebest/ai-vfx-studio/blob/main/docs/verification.md).

Licensed under GPL-3.0-or-later. Checksums are in `SHA256SUMS.txt`.
