# Troubleshooting

| What you see | What to do |
|---|---|
| "ffprobe was not found" | `winget install Gyan.FFmpeg`, then restart the studio. Or set `VFX_STUDIO_FFMPEG` and `VFX_STUDIO_FFPROBE` to the programs |
| Poor or failed solve | Exclude moving people and cars (area tool, or a mask layer with *Ignore when tracking*). Try *High quality*, then *Enhance contrast*. Enter the focal length if you know it |
| "Insufficient parallax" | The camera turned but did not travel. The tripod solve is right for that. For depth, film with sideways movement |
| "This camera move fits any focal length from…" | Moving straight ahead hides the focal length. Enter it under Tracking, Camera |
| Objects slide in Blender | Look at the timeline: yellow and red bars are uncertain frames. In Blender press *Check alignment*; above 0.5 px, update the assets |
| Object drifts slowly over a long shot | There is no loop closure. Shorten the range or solve it in parts |
| The mask covers an object that is in front | Masking, *Depth order*: choose *Set by hand*. In Blender, change *Distance offset* or the layer's order |
| "has too few solved points to know its distance" | The object is plain or moving. Set its distance by hand |
| Mask loses the object | Go to that frame, correct it with click or brush, approve it, propagate again |
| GPU memory runs out | Close other GPU programs or use the *Preview* quality for depth |
| Colors differ in Blender | Leave *Keep footage colors* on; it sets the view transform to Standard |
| Export says a file is in use | Blender still has the scene open. Close it or export to a new folder |
| Anything else | `%USERPROFILE%\.ai-vfx-studio\worker.log` and `app.log` |
