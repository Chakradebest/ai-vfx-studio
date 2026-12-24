# Verification report, 2026-12-23

117 automated tests: 56 unit, 12 media, 21 solver, 13 workflow, 7 application, 8 Blender. All pass on
the machine in [environment.md](environment.md). **All footage is generated.** No real camera footage has been tested.

## Camera accuracy against ground truth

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
| Long shot solved in parts (160 frames) | 0.22% | 0.16% | 0.05° | 2%, 0.5%, 0.15° |
| 9,600 frames, 483 keyframes (manual run) | 0.13% | 0.39% of one pass | – | – |

The same dolly without a mask is rated *poor* with a warning. A blank clip fails with advice. A cut is found at the exact frame.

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
| 17–19 | Tests, installation, benchmarks | this report, [installation.md](installation.md), [benchmarks](benchmarks/report.md) |
| 20 | No placeholder controls | `test_every_control_is_connected_and_named` |

## Not verified

Real footage; clips over 9,600 frames; 4K for more than 480 frames; AMD, Intel or no GPU; Linux; Blender versions other than the two above; installation on
a clean computer. Mask and depth quality was measured on simple shapes; hair, glass, reflections and motion blur were not measured.
