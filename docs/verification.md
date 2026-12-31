# Verification report, 2026-12-23

Every push is tested on Windows, macOS and Linux by GitHub Actions; the badge in the README shows the current state. GPU tests run on the
development machine, described in [environment.md](environment.md).

## Real footage

Seven shots of 200 frames from the [TUM RGB-D benchmark](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) (CC BY 4.0): 640 × 480, 30 fps,
handheld, with a rolling shutter and motion blur. A motion capture system recorded the true camera path. The studio got only the images, with default
settings. Errors are the RMS distance over all frames after similarity alignment. Repeat with `scripts/evaluate_tum.py`.

| Shot | Frames | Path | True camera path setting: error (largest) | Default setting: error (largest) | Default: image error, RMS | Focal length error |
|---|---|---|---|---|---|---|
| Handheld around a desk, fast | 0-199 | 3.0 m | 8.1 mm (24 mm) | 14.9 mm (42 mm) | 1.61 px | 1.9% |
| Handheld around a desk, fast | 200-399 | 3.5 m | 12.5 mm (29 mm) | 18.8 mm (49 mm) | 1.41 px | 5.7% |
| Handheld around a desk, fast | 400-612 | 2.8 m | 3.9 mm (15 mm) | 8.1 mm (36 mm) | 1.37 px | 2.7% |
| Handheld, small movements | 0-199 | 2.2 m | 3.3 mm (13 mm) | 9.5 mm (28 mm) | 1.07 px | 3.2% |
| Handheld, small movements | 300-499 | 2.2 m | 7.4 mm (14 mm) | 11.4 mm (23 mm) | 1.57 px | 10.0% |
| Handheld along textured boards | 0-199 | 1.3 m | 3.1 mm (8 mm) | 6.5 mm (14 mm) | 0.59 px | 0.1% |
| Handheld along textured boards | 400-599 | 1.3 m | 3.8 mm (9 mm) | 9.0 mm (26 mm) | 0.75 px | 0.7% |

All frames were solved. The *default* fits each frame to the picture as it was filmed, so that 3D objects stick to it; *true camera path* is closer to how
the camera really moved. Before drift, shutter and lens center correction were added, the three desk shots had errors of 32, 27 and 19 mm.

The published focal length belongs to a lens model with more terms than the studio's, so the last column includes that difference. The weakest
case, 10%, moves almost without turning, which hides the focal length. Enter the focal length when you know it.

![A marker placed in Blender stays on a book in handheld footage](images/real-footage.jpg)

*Frames 60, 110 and 150 of "freiburg1_desk" by J. Sturm et al., CC BY 4.0, with a red cone added in Blender 5.0.*

### 4K drone flight

A 92 second drone shot, 3840 × 2160 at 30 fps, flying a full circle around a building with traffic below. No true path is known, but the drone returns to its
start, so the first and last frames show the same features. Import, tracking and solving took 53 seconds with default settings on the development machine.

| Check | Result |
|---|---|
| Frames solved | 2,755 of 2,755, rated *good* |
| Image error | median 0.44 px, RMS 1.2 px, at full 4K |
| Same features in the first and last frame after the full circle | median 10 px apart (0.26% of the width), about 0.05% of the flight path |
| Object placed on the roof in Blender | stayed on its spot in all six views checked, first and last alike |

The export wrote a straightened 4K copy of the footage in 113 seconds.

## Generated footage with exact ground truth

960 × 540 clips of 60 frames unless noted. Position error is the largest over all frames, after similarity alignment.

| Shot | Focal length error | Position, % of path | Rotation | Tolerance (focal, position, rotation) |
|---|---|---|---|---|
| Walk past a wall | 0.05% | 0.02% | 0.03° | 2%, 0.5%, 0.15° |
| Wide lens | 0.04% | 0.05% | 0.03° | same |
| Orbit, distorted lens (k1 = -0.12) | 0.61% | 0.03% | 0.01° | same |
| Straight dolly | 0.05% | 0.15% | 0.04° | same |
| Long lens, mostly one flat wall | 1.20% | 0.30% | 0.19° | 2%, 0.5%, 0.3° |
| Zoom of 1.35× | 0.44% | 0.04% | 0.03° | 3%, 1%, 0.15° |
| Large moving object | 0.40% | 0.30% | 0.08° | 3%, 2%, 0.5° |
| Dolly dominated by a moving object, masked | 0.38% | 0.17% | 0.05° | 5%, 1%, 0.3° |
| Low contrast, enhanced | 0.94% | 0.07% | 0.07° | 5%, 2%, 0.5° |
| 240 fps, three of four frames interpolated | 0.01% | 0.02% | 0.05° | 2%, 0.5%, 0.15° |
| Lens profile measured in one shot, used in another | 0.61% (inherited) | 0.08% | 0.18° | 2%, 0.5%, 0.3° |
| Tripod pan | 0.09% | – | 0.02° | 1%, –, 0.15° |
| Long shot solved in parts (160 frames) | 0.18% | 0.03% | 0.02° | 2%, 0.5%, 0.15° |
| 9,600 frames, 483 keyframes (manual run) | 0.13% | 0.39% of one pass | – | – |

The same dolly without a mask is rated *poor* with a warning. A blank clip fails with advice. A cut is found at the exact frame.

## Do still objects stay put?

This is what counts in the end, and until 0.1.4 it was not tested directly. Still markers are placed on real surfaces by clicking, the shot is rendered with
the add-on's compositing, and the markers are found again in the finished pictures.

| Footage | Result |
|---|---|
| Generated, plain and distorted lens, floor, walls and crate (`tests/blender`, Blender 5.0 and 4.2) | median 0.1 px, largest 0.7 px of 960 |
| Rendered courtyard, whole floor, 144 frames (`examples/plaza`) | median 0.05 px, largest 0.26 px of 1280 |
| Generated walk, orbit and dolly shots where the floor is in view | median 0.02 to 0.07 px, largest 0.6 px of 960 |
| 4K drone flight, spots the add-on is sure about, 60 to 240 frames later | median 0.9 to 2.2 px of 3840; 3 to 12% differ by over 10 px |
| 4K drone flight, spots it calls unclear, 60 to 240 frames later | median 2.6 to 4.7 px of 3840; 15 to 37% differ by over 10 px |

The test found two faults. The floor was slightly tilted or too high (up to 1.5 px of slip), and missed when little of it was in view. Floor detection was
rewritten. And in a shot with only 6 tracked points on the floor, the studio silently guessed a floor 28 cm too high, on which objects slid by up to 42 px.
There is still no floor to be found in that shot, but the studio and the add-on now say so, and *Place on footage* works without one. In 120 generated scenes
without any floor in view, a floor was wrongly reported in 2.

**Where a click lands.** One lucky click per surface proves little: on macOS an object on a narrow box side drifted 2.2 px while Windows passed. So thousands of
clicks were tried on every surface of eight generated shots, four of them never used for tuning. Share of clicks that end up more than 2 px off:

| Clicks | First version | Now | Now, when the add-on is sure |
|---|---|---|---|
| Four unseen shots, at least 25 px from an edge, all points | 2.2% | 0.2% | |
| Four unseen shots, at least 25 px from an edge, also with 25 to 50% of the points removed | 4.1% | 0.9% | 0.3% |
| Four unseen shots, at least 14 px from an edge, also with 25 to 50% of the points removed | 10.7% | 3.5% | 0.6% |

Right beside an edge the points alone cannot always tell which surface was meant. The add-on then says it is not certain. `tests/integration/test_placement.py`
repeats this check on every system.

## Version 0.3: moving things, light, people

Measured on rendered clips of a courtyard whose truth is written next to them (`scripts/make_demo_clip.py`), and tested again on generated clips on every system (`tests/integration/test_moving.py`, `tests/unit/test_motion.py`).

| What | Result |
|---|---|
| A crate that stands, slides 4.7 m, turns 86° and stands again, camera 3.5 to 5 m away | place: median 1.6 cm, largest 2.1 cm; turn: median 0.2°, largest 0.5° |
| Its size, truly 0.95 × 0.65 × 0.60 m | 0.96 × 0.61 × 0.62 m |
| Frames in which it stands still, truly 1 to 36 and 120 to 144 | 1 to 36 and 120 to 144, with exactly one place each |
| A crate that never moves, marked as moving | moves 0.000 |
| Jelly on the crate, simulated in Blender | stays within 1 cm of its place on it |
| Direction of the sun from the picture alone, rendered courtyard | 4 to 6° off in repeated builds, nearly all of it in the height of the sun |
| Direction of the sun from the picture alone, drone clip, against its flight record | 10° off. The app uses the flight record there |
| Brightness in the sun against shade, red, green, blue, truly 3.6, 2.8, 2.2 | 3.2 to 3.3, 2.9 to 3.2, 2.4 to 2.7 |
| A walking figure, truly 1.77 m tall | 1.77 m; place: median 4 cm, 90% within 12 cm |
| A roughly drawn box around the crate, four sizes | the same outline every time; before, three of four gave the floor |

On the 4K drone clip a car was followed at a steady 73 to 74 km/h with 0.13 px error and measured as 1.9 × 3.7 × 1.8 m. Its true speed and size are not known. Marking it took about 70 s, the crate in the 6 second clip 37 to 57 s.

**Not measured:** things that fly or are carried, in real footage; people in real footage; indoor light with several lamps, which is reduced to one direction.

## Version 0.2: speed

One 92 second 4K clip (H.264, 100 Mbit/s, 2,755 frames, drone), on a laptop with an RTX 5080, whole jobs including decoding and saving:

| Job | Time | Before (0.1.4 as installed, AI on the processor) |
|---|---|---|
| Mask through the whole clip, EdgeTAM | 68 s | about 2.5 s per frame (SAM 2.1 Small, the model alone) |
| Mask, every second frame | 52 s | |
| Depth, balanced | 79 s | about 0.5 s per frame, the model alone |
| Depth, preview | 25 s | |
| 3D scene, balanced: 64 views, 2.1 million triangles, 247 objects | 180 to 190 s | not available |
| Corrected copy of the footage at export | about 65 s | about 120 s |

On the Intel graphics of the same laptop, the model alone: masks 0.19 s per frame, preview depth 0.09 s per frame. On its processor: masks 0.41 s per frame.

**Same answers.** The converted depth model differs from the original PyTorch model by 0.03% on average. EdgeTAM compared with SAM 2.1 over 300 frames of the drone clip: IoU 0.92 to 0.93, while SAM 2.1
Small and Base+ agree with each other at 0.93 to 0.94. Against exact masks of a generated wall, the IoU is 0.999.

## Scene models

| Check | Result |
|---|---|
| Generated room with known walls, fast setting, 9 views (`tests/integration/test_scene.py`) | median distance to the true surfaces below 3 cm, 85% within 12 cm; this is a limit in the tests on every system |
| Drone clip: measured distances against tracked points | median 0.6% of the distance; 90% within 15% |
| Drone clip: tracked points to the finished surface | median 0.24 m, 80% within 0.46 m (cells of 0.45 m) |
| Blender 5.0 and 4.2 | every triangle and object arrives in place, a second import changes nothing, modes work (`tests/blender`) |

**Real size.** The flight record of the drone clip puts the camera 34 to 81 m high in the scene; the record itself says 35 to 76 m. Three separate thirds of the clip gave scales within 6% of each other. The old
assumption of 30 m made everything 1.8 times too small.

**Lens from the picture.** 3 to 6% off on three realistic clips, up to 50% off on abstract generated rooms. It is therefore only a hint and never overrides the solve.

**Names** (0.2.1). 64 places on five frames of the drone clip were marked by hand as building or tree before the results were scored: 0.2.0 named 46 right, 0.2.1 names 57 right.
One clip is no proof for others.

**Moving cars** (0.2.1). In the twelve views that were looked at, every car driving on the road was left out and the parked ones stayed. Seen from above, no car is left on the road; in 0.2.0 there were about ten.

**Masks in Blender** (0.2.1), on the drone clip, a building of 34 by 30 m:

| Check | 0.2.0 | 0.2.1 |
|---|---|---|
| Outline in the render against the mask, 3 frames | 99.7 to 99.8% | 99.8 to 99.9% |
| Objects standing on the roof that stay visible, 225 places on 56 frames | 57% | 95% |
| Blender's 3D view after an import | no masks | as the render |

**Not measured:** AMD graphics cards, Macs with a screen, and graphics cards on Linux.

## Blender 5.0.1 and 4.2.16

| Check | Result | Tolerance |
|---|---|---|
| Imported camera against solver pixels, 720 points | largest 0.0003 px | 0.05 px |
| Object behind the wall: pixels wrongly hidden or shown | 0.1–0.2%, with a distorted lens 0.6% | 5% |
| Object in front of the wall stays visible | over 99.9% | 97% |
| Footage on the right frame (first, middle, last) | exact | exact |
| Second import | no duplicates, user objects kept | |

## Acceptance criteria

| # | Criterion | Evidence |
|---|---|---|
| 1–4 | Launch, import, metadata, scrubbing | `test_app`, `test_media` |
| 5–7 | Real tracking, validated result or clear failure, path and points shown | `test_solver`, `test_app` |
| 8 | Intrinsics with documented conventions | [exchange-format.md](architecture/exchange-format.md), `test_camera` |
| 9 | Save and reopen | `test_project`, `test_app` |
| 10–11 | Masks generated, corrected, exported | `test_workflow` |
| 12–14 | Add-on import, matching projections, occlusion | `tests/blender` |
| 15–16 | Visible errors, safe cancel | `test_app` (also after killing the engine) |
| 17–19 | Tests, installation, benchmarks | GitHub Actions, this report, [installation.md](installation.md), [benchmarks](benchmarks/report.md) |
| 20 | No placeholder controls | `test_every_control_is_connected_and_named` |

## Not verified

Footage from phones and action cameras; clips over 9,600 frames; 4K for more than 480 frames; AMD and Intel GPUs; Macs other than the virtual ones
at GitHub; Linux with an NVIDIA GPU; the download of NVIDIA support inside the packaged app (its files were tested, taken from a local copy). Mask and
depth quality was measured on simple shapes; hair, glass, reflections and motion blur were not measured.
