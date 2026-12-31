# Troubleshooting

| What you see | What to do |
|---|---|
| Windows or macOS blocks the app | The builds are not signed. Windows: More info, Run anyway. macOS: System Settings, Privacy & Security, Open Anyway |
| The window does not open on Linux | Install the Qt libraries listed in [installation.md](installation.md) |
| Video problems | Set `VFX_STUDIO_FFMPEG` to another FFmpeg 5.1 or later |
| Masks or depth are slow | *System* says whether AI runs on the graphics card. After a driver update press *Check the graphics card again*. Choose *Preview*, or *Every second frame* for masks |
| Wrong or empty masks or depth | Start the studio with `VFX_STUDIO_AI=cpu` to use the processor, and please report it |
| The 3D model has holes or bent surfaces | Those places were seen from too few sides. Choose *Detailed*, or film slowly around them |
| Objects have wrong names, or one object came in parts | Names are guesses. Double-click to rename; choose parts with Ctrl and press *Join* |
| "A scene can only be built when the camera moved" | The shot was solved as a tripod shot. Distances need sideways movement |
| Poor or failed solve | Exclude moving people and cars (area tool, or a mask layer with *Ignore when tracking*). Try *High quality*, then *Enhance contrast*. Enter the focal length if you know it |
| "Insufficient parallax" | The camera turned but did not travel. The tripod solve is right for that. For depth, film with sideways movement |
| "This camera move fits any focal length from…" | Moving straight ahead hides the focal length. Enter it under Tracking, Camera |
| Objects slide in Blender | Most often the object is at the wrong distance: use *Move the selected object* and click its surface. Otherwise look at the timeline: yellow and red bars are uncertain frames. In Blender press *Check alignment*; above 0.5 px, update the assets |
| Object drifts slowly over a long shot | There is no loop closure. Shorten the range or solve it in parts |
| Masks look wrong in Blender | Press *Fast* or *Rendered* at the top of the VFX Studio tab. When the tab says that the export was made by an older studio, press *Export again* |
| Blender says that VFX Studio was not found | Open the app once. It then tells the add-on where it is |
| "This project is open in VFX Studio" | Building the scene and setting floor or size from Blender change the project. Close it in the app first |
| Objects jump or fly away when physics starts | They overlap with something. Move them apart and calculate again |
| A moving thing drifts or has the wrong size | Draw the box on a frame where it is large and complete, with its foot in the picture. Is it carried or thrown? Choose *It flies, falls or is carried* |
| Shadows are missing in the render | They need Cycles and the reconstructed scene: *Match light and shadows* sets both |
| Houses are called trees, or cars are painted on the road | The scene was built with 0.2.0. Press *Build scene* again. For single mistakes use *Correct an area* |
| The mask covers an object that is in front | Masking, *Depth order*: choose *Set by hand*. In Blender, change *Distance offset* or the layer's order |
| "has too few solved points to know its distance" | The object is plain or moving. Set its distance by hand |
| Mask loses the object | Go to that frame, correct it with click or brush, approve it, propagate again |
| GPU memory runs out | Close other GPU programs or use the *Preview* quality for depth |
| Colors differ in Blender | Leave *Keep footage colors* on, under *Cut out > Mask settings*; it sets the view transform to Standard |
| Export says a file is in use | Blender still has the scene open. Close it or export to a new folder |
| Anything else | `worker.log` and `app.log` in `.ai-vfx-studio` in your home folder |
