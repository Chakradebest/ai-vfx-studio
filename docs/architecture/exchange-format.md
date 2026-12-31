# Scene folder, format 1.1

`scene.json` is the manifest. All other paths are relative to it, except the footage when the original file is used
(`plate.external: true`). The validator is `studio/schemas/exchange.py`, one standard-library file that the add-on carries
unchanged. A newer major version is refused with a message; older minor versions are migrated.

| File | Content |
|---|---|
| `data/camera.npz` | `frames` (N), `matrix_world` (N,4,4), `focal_px`, `lens_mm`, `status`, `error_px` |
| `data/frame_map.npz` | `export_frame`, `source_frame` (from 0), `seconds` (real presentation time) |
| `data/points.npz`, `.ply` | `xyz` in scene units, `rgb`, `confidence` 0–1, `error_px`, `track_length` |
| `data/reference.npz` | `frame`, `xyz`, `uv`: pixels the camera must reproduce, computed from the solver pose |
| `data/distance_<layer>.npy` | Distance of a mask layer along the viewing axis, per frame, in scene units |
| `masks/<layer>/<frame>.png` | 8 bit gray, at most 1920 wide, 255 is the object |
| `masks/<layer>/distance/<frame>.exr` | Optional, since 0.2.1, named in `distance_map`: distance of the object at every pixel, channel `Y`, 480 wide |
| `data/solid_<layer>.npz` | Optional, since 0.3.0, named in `solid`: how much room a person takes. `frames`, `middle` (N, parts, 3), `half` (parts, 3), `turn`, `foot` |
| `moves/<id>/path.npz` | Since 0.3.0: `frames` and `matrix` (N,4,4), object to world, of something that moves. The object stands on Z = 0 of its own space |
| `moves/<id>/shape.npz`, `stills/` | Its mesh as in `model`, plus `body_vertices` and `body_faces`, a closed hull for physics |
| `light/surroundings.exr` | Since 0.3.0: the surroundings as one picture of all directions, in Blender's layout |
| `studio.json` | Not part of the format: the project, the footage and other shots on this computer, for the add-on. Leave it out when you share a scene |
| `depth/<frame>.exr` | Channel `Y`, half float, distance along the viewing axis in scene units |
| `occluders/<layer>.npz` | `vertices` in scene coordinates and `faces` (triangles). Without `faces` the vertices are one polygon |
| `lens/undistort.exr`, `redistort.exr` | ST maps (R = x, G = y, origin bottom left), only when the lens distorts |
| `plate/` | Footage without distortion, only when the original cannot be used |

## Conventions

- World: right-handed, Z up. Units are meters when `scene.metric` is true, otherwise arbitrary.
- `model` (optional, since 0.2.0): the reconstructed scene. `file` is an npz with `vertices`, `faces`, `owner` (object index per triangle), `still` (index into `views`, -1: none), `uv`
  (per triangle corner, 0 to 65535, origin at the bottom left) and `rgb` per vertex. `objects` is a JSON file with `views` (source frames) and `objects`. `stills` is a folder with one
  undistorted JPEG per view, named by its frame.
- `light` (optional, since 0.3.0): `to_sun`, the irradiance of the `sun` in Blender's unit, the radiance of the `sky`, `softness` in degrees, `source` (picture or flight record).
- `scene.floor` (optional, since 0.1.4) is true when Z = 0 is a floor found in the footage or set by the user. When false, Z = 0 is only a guess.
- `matrix_world`: camera to world, row-major, for column vectors. Camera axes: x right, y up, looking along -Z (Blender).
- Pixels: (0, 0) is the top-left corner of the image, the center of the first pixel is (0.5, 0.5), y down.
- Projection of a camera-space point: `u = cx - fx * x / z`, `v = cy + fy * y / z` (z is negative ahead of the camera).
- Blender lens: `sensor_fit = HORIZONTAL`, `lens = fx * sensor_width / width`, `shift_x = (width/2 - cx) / width`,
  `shift_y = (cy - height/2) / width * fx / fy`.
- Distortion (Brown): `xd = x (1 + k1 r² + k2 r⁴) + 2 p1 x y + p2 (r² + 2x²)`, and the same for y with p1 and p2 exchanged.
  Plate, masks, depth and camera in the folder are already undistorted when `distortion.removed_from_plate` is true.
- `status`: 0 keyframe, 1 solved, 2 interpolated, 3 not solved.
- The solver's own world uses the computer vision convention (y down, z forward). `scene.solver_to_scene` is the 4x4
  similarity from there.
