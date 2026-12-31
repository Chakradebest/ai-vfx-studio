# User guide

New here? Open **Help** in the app and watch the tutorial first.

## Filming for a good solve

Move sideways, not only forward, and not only by turning on the spot. Keep still objects at different distances in view. Use a fast
shutter, lock focus and zoom, and turn stabilization off if the camera allows it: it warps every frame differently.

## Media

Import MP4, MOV, MKV and most other videos, or a numbered PNG, EXR, JPEG or TIFF sequence. The original is never changed. Make a
**proxy** if scrubbing 4K feels slow; tracking and export still use the original. *Light* makes one by itself. Set the **range** with the timeline handles or I and O.

**The camera is recognized by itself.** Media shows what the file states (lens, aperture, exposure time, ISO). When it does not state the lens, an AI model estimates it from the picture;
this is only a starting point, and the solve measures the real value. Many drones store a flight record in the clip. The studio reads height and movement from it and gives the scene its real
size. Coordinates are never stored in the project.

## Tracking

![The Tracking page](../images/tracking.png)

**Track and solve** does everything. The result shows the error (below 0.5 px at 1080p is very good), the focal length and how certain it
is. In the viewer, green points agree with the camera, yellow ones do not, red ones are disabled.

In the timeline a low green bar means a well solved frame. Red means unsolved. Paler bars are interpolated frames in high frame rate
footage; the studio checks them and solves the difficult ones properly.

- **Ignore areas** (R): click around moving things, double-click to finish.
- **Add a point** (A) on something you want followed. **Select** (S) and press Delete to leave points out. Then solve again; the tracks
  are reused, so this takes seconds.
- **Camera** shows what was found out. Nothing has to be set. If you know the lens better, turn on *Set the camera by hand*: *Roughly known* still refines the value, *Known exactly* keeps it.
- **Rolling shutter:** phones and most cameras read the picture row by row, which bends fast movement. The studio measures this and corrects it.
  *Fit the picture* (default) keeps 3D objects on the footage. *True camera path* is smoother and more exact in space, for example for measuring.
- **Lens profile:** *Save lens from this solve* keeps the focal length and distortion for other shots with the same lens and zoom setting.
- Every solve is kept. Double-click one under **Solves** to return to it.

**Focal length, size and movement are linked.** A single camera cannot tell a small near scene from a large far one, and when it only
moves forward it cannot tell a long lens from a stretched scene. The studio reports such cases instead of hiding them.

## Scene

![The Scene page](../images/scene.png)

**Build scene** reconstructs everything the camera saw. It compares many views of the clip, measures the distance of every pixel, and builds one surface with the picture of your video on it.
Then it names what it sees and splits the surface into objects. *Fast*, *Balanced* and *Detailed* decide how fine it is.

- **3D model:** drag to turn, middle button to move, wheel to zoom. Click an object to choose it.
- **Map:** everything from above, with names, a scale, and the way of the camera. Click, drag and zoom work here too.
- **Objects:** untick what should not go to Blender. Double-click to rename. Choose several with Ctrl and press **Join** when one thing came in parts.
- **Make a mask** outlines the chosen object on the frame that shows it best and adds it as a mask layer.

![The map](../images/map.png)

What the camera never saw is missing. Ground that is hidden under trees or behind houses is filled in and is a separate object, *Filled ground*. Cars, people and animals that move are recognized and left out; parked cars stay. The
names are guesses by an AI model that knows 150 kinds of things; expect some wrong ones. It works best when the camera moves around or along the place.

**Footage** shows every dot in the color of what it lies on: orange for ground, blue for buildings, green for trees, red for cars, and other colors for other things. Press **Correct an area** and drag a box around
something that was recognized wrongly. Say what it is, or let the app look again more closely. It is found again from other places of the camera, so the correction holds for the whole scene, and it is kept when you build again.

**Mark a moving thing**, then drag a box around a car, a box or anything stiff that moves by itself. The app follows points on it, solves its movement against the camera, and measures its shape. *Contact* tells whether it stays
on the ground; *Find out* is right for most. In Masking, *This moves* does the same with a mask you already have. See *The VFX Studio tab in Blender* for what to do with it.

**Ground, origin and size.** The floor is detected when it is visible. Without a flight record the scene is scaled as if the camera were 1.6 m above it, or 30 m when it clearly flies. For real units,
turn on *Pick points*, click two points whose distance you know, enter it and press **Set distance**. Three or more points can define the ground. The model follows such changes.

## Masking

1. Click the object. Right-click or Shift-click removes parts. Or draw a box, or paint.
2. **Use this mask** makes it a key frame. **Propagate** follows the object through the range.
   *Propagate all layers together* follows several objects in one pass, which takes little longer than one.
3. Where it goes wrong, correct one frame and propagate again. Your key frames always win.

*Find objects on this frame* highlights suggestions under the mouse. *Edges* changes the outline without touching the stored mask.
Hair, motion blur, glass and reflections need manual work: use *Follow image edges*, *Feather* and the brush.

**Depth order** decides what a layer covers. *From solved points* uses the real distance of the object, so your 3D objects can pass in
front of it as well as behind. Marked moving things and people who were cut out have their own distance. For other moving objects set it by hand or use *Always in front*.

## Depth

Estimates which surfaces are nearer and scales the result to your scene. It is approximate: good for quick occlusion against complex
surroundings, not for clean edges. The typical error against the solved points is shown.

## Export and Blender

The export folder contains everything; see [the format](../architecture/exchange-format.md). If the lens distorts, a corrected copy of the
footage is written, because Blender cameras have no distortion. ST maps for adding it back are in `lens/`.

Exporting again is fast: footage and masks that have not changed are kept. In Blender press **Update imported assets** afterwards; your own objects stay as they are.

### The VFX Studio tab in Blender

Press N in the 3D view. **Import project** opens an export. Or stay in Blender: **Track a video**, or drag a video into the 3D view. The studio then works in the background, and the result opens by itself.

*Fast* shows footage, masks and your objects together. *Rendered* adds real light and shadows. *3D scene* lets you walk around in the reconstructed place. **Render video** writes an mp4 with the
original sound next to your footage and never overwrites anything.

**Add objects.** Choose a shape, text or your own model, press **Add with a click** and click where it goes. On the ground it stands and faces the camera, on a wall it hangs flat. The wheel changes its size.
*Move the selected object* does the same with an object that is there. An object that slides is at the wrong distance: click again on the surface, not on its edge.

**Cut out and masks.** **Cut out**, then click on a person or a thing. Shift adds to the chosen cut-out, Alt takes away. People who were cut out stand where their feet touch the ground, so your objects
can be in front of or behind them, and they push over what stands in their way. A layer *by distance* hides only what is behind it, with a distance for every pixel where the scene model or the
movement gives one. Under *Mask settings*, *Use estimated depth* hides objects behind many surfaces at once, with soft edges. *Use selection as occluder* makes a stand-in of your own mesh.

**Moving things.** **Mark a moving thing**, then drag a box around something stiff that moves, such as a car or a box. It becomes an object with its real shape on its real way. When the camera sees the
ground under it, the ground gives its size; otherwise it is found from the movement, which is less exact. Things that are too small to follow by detail are followed by their outline.

**Physics.** Choose for each object whether it is *Solid*, *Jelly*, *Fixed* or without physics, its weight and its bounce, and press **Calculate physics**. Objects fall, stand on the ground, on roofs and on moving
things, bounce off walls, and are pushed by what moves. Press it again after every change. *Remove physics* puts everything back. **Break the ground** cracks it where you click, at the current frame.

**Light and shadows.** **Match light and shadows** places the sun where it stands in the footage, found from the shadows in the reconstructed scene, or from the time and place in the flight record of a drone.
It takes the color and strength of sun and sky, and a picture of the surroundings for reflections. The reconstructed scene catches your shadows and hides what is behind it, but is not visible itself. *Turn the sun*
corrects the direction: the end of the shadow follows the mouse. *Save HDRI* writes the light to a file. Rendering uses Cycles.

**Reconstructed scene.** Every object is its own mesh, with its origin on the ground, sorted into collections. *In renders* decides what it does: *Visible*, *Hides what is behind it*, *Catches shadows* or
*Not rendered*. *By kind* colors it: ground orange, buildings blue, trees green, cars red. To paint a building select it, choose a picture and press **Paint it**.

**Floor and size.** *Set floor*: click on the floor when the ground is wrong. *Set size*: enter how long something is and click its two ends. Nothing moves in the picture.

**Several shots.** A video with cuts opens as one Blender scene per shot, and the scene *Whole video* plays and renders them in order.

`examples/make_demo_scene.py` builds a complete shot from the example.

## Preferences

Top right, or Ctrl+comma: 31 color themes, most with a dark and a light version, six app icons, and sounds. Footage and the 3D view always stay on neutral dark gray, so a theme never changes
how the colors of your shot look.

## System

Shows what your computer does, which AI models are there, and what AI runs on. The first time a model is used, the studio compares the graphics card with the processor. It uses the graphics card
only when its answers are right and it is faster. After a driver update, press *Check the graphics card again*.
