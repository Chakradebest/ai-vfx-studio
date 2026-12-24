"""Renders the tutorial's shot: blender -b shot.blend --python scripts/tutorial_render.py -- <folder>"""

import os
import sys

import bpy

sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = 32
sc.render.use_motion_blur, sc.render.motion_blur_shutter = True, 0.25  # like the clip
p = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA", "METAL"):
    try:
        p.compute_device_type = kind
        p.get_devices()
    except TypeError:
        continue
    if any(d.type == kind for d in p.devices):
        for d in p.devices:
            d.use = d.type == kind
        sc.cycles.device = "GPU"
        break
sc.render.resolution_percentage = 100
sc.render.threads_mode, sc.render.threads = "FIXED", max(2, (os.cpu_count() or 4) // 3)
sc.render.image_settings.file_format = "PNG"
sc.render.filepath = os.path.join(sys.argv[sys.argv.index("--") + 1], "")
bpy.ops.render.render(animation=True)
