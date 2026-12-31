**Your 3D objects now live in the real place.** They ride on moving things, get knocked over, cast shadows on real walls, and Blender can do nearly everything by itself.

**In the app**
- **Dots in the color of what they lie on:** orange ground, blue buildings, green trees, red cars, and a color of its own for everything else. See *Footage* in Scene.
- **Correct an area:** drag a box around something that was recognized wrongly and say what it is, or let the app look again.
- **Mark a moving thing:** drag a box around a car or a box that moves. Its way through the scene and its shape are measured. In a test with a known crate the way was within about 2 cm at 4 m distance.
- **Videos with several shots:** *Track every shot* gives each one a camera of its own.
- Drawing a loose box around an object now selects the object, not the ground around it.

**In Blender (add-on 0.4.0)**
- **Track a video** without leaving Blender: drag it into the 3D view.
- **Add with a click:** shapes, text or your own models. They stand on the ground and hang on walls.
- **Match light and shadows:** the sun stands where it stands in the footage. Shadows fall on real ground and walls, mirrors show the real place. *Turn the sun* corrects it by hand, *Save HDRI* keeps it.
- **Physics:** objects fall, bounce off real walls, ride on moving things and are pushed over by them. *Jelly* wobbles.
- **Cut out:** click on a person. Your objects go behind, and the person pushes over what stands in the way.
- **Break the ground:** pieces with the real picture of the ground, a pit and dust.
- **Paint a building** with a picture that goes all the way round and keeps the light on the wall.
- **Render video** writes an mp4 with the original sound next to your footage.
- **Set floor**, **Set size**, **Build the place in 3D** and **Export again** work from Blender too.

**Masks in Blender**
- **The app now updates the add-on in Blender by itself**, and both warn when an export was made by an older version. Old add-ons and exports showed less exact masks even after the app was updated.

**Lighter on laptops**
- Without a graphics card, building the 3D scene needs far less memory: 4.3 GB at most instead of 14.3 GB in our test scene, at the same speed. On Linux, memory is given back after every job.

**After the update:** open the app once, restart Blender, and press *Export* once more in existing projects. Press *Build scene* again to get the light of the footage.

**Download**
- **Windows 10 or 11:** `VFX-Studio-Windows-Setup.exe`. For laptops without a graphics card: `VFX-Studio-Light-Windows-Setup.exe`.
- **macOS 15 or later, Apple silicon:** `VFX-Studio-macOS-AppleSilicon.dmg` or `VFX-Studio-Light-macOS-AppleSilicon.dmg`.
- **Ubuntu 22.04, Debian 12 or later:** `VFX-Studio-Linux-x64.deb` or `VFX-Studio-Light-Linux-x64.deb`. Other Linux systems: the `.tar.gz` files.
- **Blender 4.2 or later:** `vfx_tracking_studio-0.4.0.zip`. The app can install it.
- **Windows without installing:** `VFX-Studio-Windows-Portable.zip`.

The builds are not signed, so the first start shows a warning. Windows: More info, Run anyway. macOS: System Settings, Privacy & Security, Open Anyway.

**Known limits:** the names of objects are guesses and sometimes wrong. What the camera never saw is missing or filled in. Moving things must be stiff. Real light needs the 3D scene, and without a flight record the height of the sun can be some degrees off. Shadows need the Cycles renderer. Real AMD cards, Macs with
a screen and Linux graphics cards could not be tested; the app checks the graphics card itself and uses the processor when results differ.
See the [verification report](https://github.com/Chakradebest/ai-vfx-studio/blob/main/docs/verification.md).

Licensed under GPL-3.0-or-later. Checksums are in `SHA256SUMS.txt`.
