The first public version. Turns a video into a camera-tracked 3D scene for Blender, with masks and depth, so real objects can cover your 3D objects.
Everything runs on your own computer.

**Download**
- **Windows 10 or 11:** `VFX-Studio-Windows-x64.zip`. Extract everything, open `VFX Studio.exe`.
- **macOS 15 or later, Apple silicon:** `VFX-Studio-macOS-AppleSilicon.dmg`. Drag the app to Applications.
- **Linux, x86-64:** `VFX-Studio-Linux-x64.tar.gz`. Extract, run `./VFX\ Studio`.
- **Blender 4.2 or later:** `vfx_tracking_studio-0.1.0.zip`. The app can install it: Export, *Install add-on in Blender*. Or use Install from Disk.

The builds are not signed, so the first start shows a warning. Windows: More info, Run anyway. macOS: System Settings, Privacy & Security, Open Anyway.

AI masks and depth need two models (284 MB), downloaded in Diagnostics. On Windows with an NVIDIA GPU, *NVIDIA GPU support for AI* there makes them much
faster (2.3 GB).

**Known limits:** tested on real handheld footage at 640 × 480 and on generated footage up to 4K, not yet on phone, drone or action camera clips. No
AMD or Intel GPU was tested. Very long walks can drift. See the [verification report](https://github.com/Chakradebest/ai-vfx-studio/blob/main/docs/verification.md).

Licensed under GPL-3.0-or-later. Checksums are in `SHA256SUMS.txt`.
