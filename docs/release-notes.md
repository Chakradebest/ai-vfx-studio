**Rebuild the whole scene.** The app now makes a 3D model of the place in your video. Buildings, trees, cars, walls and furniture are separate, named objects, and a map shows
where everything stands. One click brings it to Blender.

**New**
- **Build scene**: a textured 3D model of everything the camera saw, split into objects. Rename, hide or join them, or turn one into a mask.
- **Map**: the scene from above, with names, sizes and the way of the camera.
- **In Blender**: *Import the scene*. Show it, relight it, or let it invisibly catch shadows and hide what is behind it.
- **Camera details are found automatically**: lens, distortion, rolling shutter, and exposure when the file states it. Drone clips with a flight record get their real size in meters.
- **VFX Studio Light** for laptops without a graphics card, for Windows, macOS and Linux.

**Much faster**
- **AI now runs on your graphics card without any setup**: NVIDIA, AMD and Intel on Windows, Apple on the Mac, Vulkan on Linux. Before, it needed a separate 2.3 GB download and otherwise ran on the processor.
- On a laptop with an RTX 5080, a mask through 92 seconds of 4K takes 68 s, and depth 79 s.
- Several masks can be propagated together in one pass. Outlines follow the picture's edges more closely.
- The models come with the app. Nothing has to be downloaded.
- When a graphics card stops decoding in the middle of a clip, the processor continues instead of the job failing.

**New look**
- A clear, compact window without glass effects. Pages are at the top, tools above the picture.
- **Color themes now change the whole window.** Before, the footage colored it and covered the theme.
- A longer tutorial with chapters, and a new Help page.

**After the update**, press *Install add-on in Blender* in Help again. Old projects keep working. Solve them again to get real sizes from a flight record.

**Download**
- **Windows 10 or 11:** `VFX-Studio-Windows-Setup.exe`. For laptops without a graphics card: `VFX-Studio-Light-Windows-Setup.exe`.
- **macOS 15 or later, Apple silicon:** `VFX-Studio-macOS-AppleSilicon.dmg` or `VFX-Studio-Light-macOS-AppleSilicon.dmg`.
- **Ubuntu 22.04, Debian 12 or later:** `VFX-Studio-Linux-x64.deb` or `VFX-Studio-Light-Linux-x64.deb`. Other Linux systems: the `.tar.gz` files.
- **Blender 4.2 or later:** `vfx_tracking_studio-0.3.0.zip`. The app can install it.
- **Windows without installing:** `VFX-Studio-Windows-Portable.zip`.

The builds are not signed, so the first start shows a warning. Windows: More info, Run anyway. macOS: System Settings, Privacy & Security, Open Anyway.

**Known limits:** the names of objects are guesses and sometimes wrong. What the camera never saw is missing or filled in. Moving things are not part of the model. Real AMD cards, Macs with
a screen and Linux graphics cards could not be tested; the app checks the graphics card itself and uses the processor when results differ.
See the [verification report](https://github.com/Chakradebest/ai-vfx-studio/blob/main/docs/verification.md).

Licensed under GPL-3.0-or-later. Checksums are in `SHA256SUMS.txt`.
