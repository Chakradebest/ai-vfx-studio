# User guide

New here? Open **Help** in the app and watch the tutorial first.

## Filming for a good solve

Move sideways, not only forward, and not only by turning on the spot. Keep still objects at different distances in view. Use a fast
shutter, lock focus and zoom, and turn stabilization off if the camera allows it: it warps every frame differently.

## Media

Import MP4, MOV, MKV and most other videos, or a numbered PNG, EXR, JPEG or TIFF sequence. The original is never changed. Make a
**proxy** if scrubbing 4K feels slow; tracking and export still use the original. Set the **range** with the timeline handles or I and O.

## Tracking

![The Tracking workspace](../images/tracking.png)

**Track and solve** does everything. The result shows the error (below 0.5 px at 1080p is very good), the focal length and how certain it
is. In the viewer, green points agree with the camera, yellow ones do not, red ones are disabled.

In the timeline a low green bar means a well solved frame. Red means unsolved. Paler bars are interpolated frames in high frame rate
footage; the studio checks them and solves the difficult ones properly.

- **Ignore areas** (R): click around moving things, double-click to finish.
- **Add a point** (A) on something you want followed. **Select** (S) and press Delete to leave points out. Then solve again; the tracks
  are reused, so this takes seconds.
- **Camera:** enter the focal length and sensor width if you know them. *Roughly known* still refines the value, *Known exactly* keeps it.
- **Rolling shutter:** phones and most cameras read the picture row by row, which bends fast movement. The studio measures this and corrects it.
  *Fit the picture* (default) keeps 3D objects on the footage. *True camera path* is smoother and more exact in space, for example for measuring.
- **Lens profile:** *Save lens from this solve* keeps the focal length and distortion for other shots with the same lens and zoom setting.
- Every solve is kept. Double-click one under **Solves** to return to it.

**Focal length, size and movement are linked.** A single camera cannot tell a small near scene from a large far one, and when it only
moves forward it cannot tell a long lens from a stretched scene. The studio reports such cases instead of hiding them.

## Scene

The floor is detected when it is visible, and the scene is scaled as if the camera were 1.6 m above it. For real units, turn on *Pick
points*, click two points whose distance you know, enter it and press **Set distance**. Three or more points can define the ground.

## Masking

1. Click the object. Right-click or Shift-click removes parts. Or draw a box, or paint.
2. **Use this mask** makes it a key frame. **Propagate** follows the object through the range.
3. Where it goes wrong, correct one frame and propagate again. Your key frames always win.

*Find objects on this frame* highlights suggestions under the mouse. *Edges* changes the outline without touching the stored mask.
Hair, motion blur, glass and reflections need manual work: use *Follow image edges*, *Feather* and the brush.

**Depth order** decides what a layer covers. *From solved points* uses the real distance of the object, so your 3D objects can pass in
front of it as well as behind. Moving objects have no solved points; set their distance by hand or use *Always in front*.

## Depth

Estimates which surfaces are nearer and scales the result to your scene. It is approximate: good for quick occlusion against complex
surroundings, not for clean edges. The typical error against the solved points is shown.

## Export and Blender

The export folder contains everything; see [the format](../architecture/exchange-format.md). If the lens distorts, a corrected copy of the
footage is written, because Blender cameras have no distortion. ST maps for adding it back are in `lens/`.

In Blender, **Import project** builds the camera, footage, points and compositing. After exporting again, press **Update imported assets**:
your own objects stay as they are.

**Placing objects so they stay locked.** An object slides when it is at the wrong distance, even if the camera is solved perfectly. Select it, press
**Place on footage** and click the surface where it should stand: floor, roof, wall or table. The add-on finds the real surface from the tracked points
around the click. Click on the surface, not on its edge. When two surfaces are possible, the add-on says that it is not certain. **Add shadow on the ground** shows the object's shadow on the footage in Cycles.

Under **Occlusion**:

| Method | Best for | Limits |
|---|---|---|
| Mask layers, by distance | Walls, doors, furniture, trees | One distance per layer and frame. An object cannot be half in front of a slanted wall |
| Mask layers, always in front | People, moving things | Covers everything |
| Estimated depth | Many surfaces at once | Soft, imprecise edges |
| Occluder geometry | Flat walls at an angle, shadows | One flat shape per layer; turn on *Render* for it, or model your own and press *Use selection as occluder* |

`examples/make_demo_scene.py` builds a complete shot from the example.

## Look and sound

**Look**, at the bottom left, or Ctrl+comma:

- **Theme:** 31 themes, most with a dark and a light version. Footage and the 3D view always stay on neutral dark gray, so a theme never changes how
  the colors of your shot look. For color work, choose *Graphite* and turn off *Color the window from the footage*.
- **App icon:** six pictures for the window and its taskbar button.
- **Glass:** liquid, frosted or solid, four kinds, and sliders for light, refraction, depth, dispersion, frost and splay. The tint adjusts itself so
  that text stays readable.
- **Motion and sounds:** both can be turned off. Sounds are calculated, not recorded.
