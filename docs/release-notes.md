**Masks in Blender are right now, and the 3D scene is cleaner.** This update fixes problems found in a real project.

**Masks in Blender**
- **Blender's 3D view shows the masks**, right after an import, as in the finished render. Before, it did not, so objects behind a building were drawn on top of it. *Show masks in the view* turns this on and off.
- **A flat sheet cut objects with straight lines** in the rendered view. It is gone. Its replacement has the real shape of the object and is hidden until you want it.
- **A distance for every pixel** instead of one for the whole object. On a building 34 m deep, objects standing on the roof now stay visible 95% of the time instead of 57%.
- Smaller mask files: the export is faster, and so is playback in Blender.

**3D scene**
- **Buildings and trees are mixed up far less often.** Pictures are also looked at in enlarged parts, so small houses are recognized, and a house among trees no longer turns into a tree. In a test with 64 marked places, 57 are right instead of 46.
- **Moving cars and people are left out**, also from the picture on the model. Roads are empty, parked cars stay.
- Points far outside the picture could be counted as visible with some lenses. Fixed.

**Help:** the tutorial has a new chapter about masks in Blender.

**After the update:** press *Install add-on in Blender*. In an existing project press *Build scene* again, then *Export*, and import the project in Blender again.

**Download**
- **Windows 10 or 11:** `VFX-Studio-Windows-Setup.exe`. For laptops without a graphics card: `VFX-Studio-Light-Windows-Setup.exe`.
- **macOS 15 or later, Apple silicon:** `VFX-Studio-macOS-AppleSilicon.dmg` or `VFX-Studio-Light-macOS-AppleSilicon.dmg`.
- **Ubuntu 22.04, Debian 12 or later:** `VFX-Studio-Linux-x64.deb` or `VFX-Studio-Light-Linux-x64.deb`. Other Linux systems: the `.tar.gz` files.
- **Blender 4.2 or later:** `vfx_tracking_studio-0.3.1.zip`. The app can install it.
- **Windows without installing:** `VFX-Studio-Windows-Portable.zip`.

The builds are not signed, so the first start shows a warning. Windows: More info, Run anyway. macOS: System Settings, Privacy & Security, Open Anyway.

**Known limits:** the names of objects are guesses and sometimes wrong. What the camera never saw is missing or filled in. Real AMD cards, Macs with
a screen and Linux graphics cards could not be tested; the app checks the graphics card itself and uses the processor when results differ.
See the [verification report](https://github.com/Chakradebest/ai-vfx-studio/blob/main/docs/verification.md).

Licensed under GPL-3.0-or-later. Checksums are in `SHA256SUMS.txt`.
