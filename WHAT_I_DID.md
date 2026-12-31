# What I did

23 December 2026. A short, exact record of this project so far.

## What you have now

A working Windows application that turns a video into a 3D scene for Blender, plus the Blender add-on that imports it.
Start it with **Start VFX Studio.cmd**. The add-on is `dist/vfx_tracking_studio-0.3.1.zip`.

## What I did, in order

1. **Checked your computer.** RTX 5080 Laptop 16 GB, 24 cores, 31 GB memory, FFmpeg 9.1, Blender 5.0.1 and 4.2.16. I read
   the design rules of Sorty and Jack and changed nothing in them.
2. **Built the video part.** Import, metadata, frame-exact scrubbing, proxies, image sequences, variable frame rate,
   decoding on the GPU.
3. **Built the camera solver.** It finds the camera path, focal length, lens distortion and 3D points. It recognizes tripod
   shots, still cameras, zooms and cuts, and says so when the footage cannot answer a question.
4. **Built masking and depth.** Click an object and it is followed through the clip (SAM 2.1). Depth comes from Depth
   Anything V2 and is scaled to the solved scene. A simpler mask engine works without AI.
5. **Built the export and the Blender add-on.** Camera, footage, points, masks, depth and a finished compositing setup.
6. **Built the application** with eight workspaces, undo, cancel, resume and saved projects.
7. **Tested, measured and fixed.** 117 automated tests pass. Then wrote the documentation and an example shot.

## What the tests showed

Tested with generated clips whose true camera is known.

| Check | Result |
|---|---|
| Focal length error, normal shots | 0.6% or less, 1.2% with a long lens on a flat wall |
| Camera position error | 0.3% of the path or less |
| Blender camera against the solver | within 0.001 pixel, in both Blender versions |
| Object behind the real wall | under 0.7% of its pixels hidden or shown wrongly |
| Mask from one click | 96% overlap with the true shape |
| 4K 240 fps tracking | 355 frames per second |
| 4K 240 fps, 480 frames, track and solve | 13 seconds |
| Long clip, 9,600 frames | tracked in 22 seconds, solved in 97 seconds |

## Mistakes I found and fixed on the way

- My first GPU tracker was four times slower than the CPU, so only the parts that are faster there use the GPU.
- The processing engine could hang on Windows. With the normal start file it would have hung on every solve; my first tests missed that.
- Long clips did not finish solving. They are now solved in overlapping parts and joined.
- Filling in masks between frames was slow; it is now three times faster.
- The last frames of high frame rate clips stayed unsolved.
- A shot dominated by a moving object was called "good". It is now rated poor, with advice to mask the object.

## What I downloaded and stored

- Python packages, in this folder (`.venv`).
- SAM 2.1 Small and Depth Anything V2 Small (284 MB), in `%USERPROFILE%\.ai-vfx-studio`, with checksums verified.
- Benchmark footage, in the same folder under `benchmark`.

I created a Git repository here, but committed nothing.

## Not finished or not proven

- **Not tested on real camera footage.** Every accuracy number above comes from generated clips.
- **Ten minutes of 4K 240 fps** was not run in full. From the measured speed, tracking would take about 7 minutes; depth and masks
  about an hour each.
- **Packaged version:** `dist/VFX Studio/VFX Studio.exe` was built and ran the whole workflow on this computer. It is not signed, is
  about 4 GB, needs FFmpeg installed, and was not tried on another computer.
- Linux, and computers without an NVIDIA GPU, have not been tested.
- No loop closure on long walks, no dense 3D meshes.

## Second round: public release

1. **Real footage.** Tested seven handheld shots with measured camera paths and found two problems that generated clips had hidden: points drifted off
   their features, and the rolling shutter bent the scene. Both are corrected now, which cut the path error on the desk shots by a third to a half, or by up to four fifths with the "true camera path" setting.
2. **macOS and Linux.** Removed the parts that needed Windows, bundled FFmpeg, and set up automatic tests and packages for all three systems.
3. **Blender.** A button installs the add-on. Checked an object placed in real footage.
4. **Open source** under GPL-3.0-or-later, with builds on the GitHub releases page.

## Third round: installers and design

1. **Installers.** A setup program for Windows and a `.deb` package for Ubuntu and Debian, next to the Mac `.dmg`. GitHub installs each one, runs a whole
   project with it, and removes it again where that applies, on every change.
2. **Design.** Studied Sorty, AeroFlow and Jack and adapted their themes, glass, motion and sounds, with credit. New icon, five alternatives.
3. **Drone test.** A 92 second 4K drone flight: tracked and solved in under a minute, and the full circle closes to about 0.05% of the path.

## Fourth round: help, and objects that stay put

1. **Help.** A tab with a video tutorial, the steps, the add-on and common problems.
2. **Still objects.** The first tutorial showed an object that was animated on purpose and looked badly tracked. Testing objects that do not move found a
   real fault in the floor detection. It was rewritten, and the add-on got *Place on footage* and shadows. The new tutorial's objects never move.

## Fifth round: the whole scene, much faster, and a new window

1. **Why AI was slow:** the installed app ran it on the processor. It now uses the graphics card without any setup, with models that come with the app.
2. **Scenes:** a 3D model of the place, split into named objects, a map of it, and import into Blender.
3. **Camera details** are found automatically. Drone clips get their real size from the flight record.
4. **A new window** without glass. Themes now really change it: before, the footage colored the window and hid them.
5. **VFX Studio Light** for small laptops, on all three systems.
6. A longer tutorial with chapters, and a new Help page.

## Sixth round: masks in Blender, better names

1. **Masks in Blender.** The files were right, but Blender's 3D view did not show masks, and a flat stand-in cut objects with straight lines. The view now shows
   the masks right after an import, and a mask has its own distance at every pixel instead of one for the whole object.
2. **Names.** Pictures are now also recognized in enlarged parts, and a house between trees is no longer dissolved into them.
3. **Moving cars** are found by comparing views, and left out of the model and its picture.

## Seventh round: things that move, light, and Blender does it all

1. **Why the masks still looked wrong:** Blender still had the old add-on and an old export. The app now updates the add-on by itself, and both warn about old exports.
2. **Dots in the color of their object,** and *Correct an area* for wrong names.
3. **Moving things:** their way and shape are solved like a second camera. Points slid at first, so every point is now compared again with key frames.
4. **Blender:** physics with jelly, people who push things, breaking the ground, paint, objects placed with a click, light and shadows of the footage, and the finished video with sound.
5. **From Blender alone:** it can ask the studio to track a video, with one scene for every shot.
6. The light test found a mistake: shade is bluer than sunlight, so sunny and shaded road had been compared with different things.
