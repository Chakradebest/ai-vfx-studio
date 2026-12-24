A new look and real installers for Windows and Linux. The app turns a video into a camera-tracked 3D scene for Blender, with masks and
depth, so real objects can cover your 3D objects. Everything runs on your own computer.

**Download**
- **Windows 10 or 11:** `VFX-Studio-Windows-Setup.exe`. Run it, then find *VFX Studio* in the Start menu. No administrator rights needed.
- **macOS 15 or later, Apple silicon:** `VFX-Studio-macOS-AppleSilicon.dmg`. Drag the app to Applications.
- **Ubuntu 22.04, Debian 12 or later:** `VFX-Studio-Linux-x64.deb`. Run `sudo apt install ./VFX-Studio-Linux-x64.deb`.
- **Blender 4.2 or later:** `vfx_tracking_studio-0.1.0.zip`. The app can install it: Export, *Install add-on in Blender*.
- **Without installing:** `VFX-Studio-Windows-Portable.zip`, or `VFX-Studio-Linux-x64.tar.gz` for other Linux systems.

The builds are not signed, so the first start shows a warning. Windows: More info, Run anyway. macOS: System Settings, Privacy & Security, Open Anyway.

AI masks and depth need two models (284 MB), downloaded in Diagnostics. On Windows with an NVIDIA GPU, *NVIDIA GPU support for AI* there makes them much
faster (2.3 GB).

**New look:** liquid glass that bends what is behind it, 31 themes, six app icons, a new main icon, soft water and glass sounds, and a drop that flows to the
selected tool. Everything can be changed or turned off under *Look*. Tracking is unchanged from 0.1.0.

**Known limits:** tested on real handheld footage at 640 × 480 and on generated footage up to 4K, not yet on phone, drone or action camera clips. No
AMD or Intel GPU was tested. Very long walks can drift. See the [verification report](https://github.com/Chakradebest/ai-vfx-studio/blob/main/docs/verification.md).

Licensed under GPL-3.0-or-later. Checksums are in `SHA256SUMS.txt`.
