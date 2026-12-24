"""Renders the tutorial's shot: blender -b shot.blend --python scripts/tutorial_render.py -- <folder>"""

import os
import sys

import bpy

sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.samples = 12
sc.render.resolution_percentage = 100
sc.render.threads_mode, sc.render.threads = "FIXED", max(2, (os.cpu_count() or 4) // 3)
sc.render.image_settings.file_format = "PNG"
sc.render.filepath = os.path.join(sys.argv[sys.argv.index("--") + 1], "")
bpy.ops.render.render(animation=True)
