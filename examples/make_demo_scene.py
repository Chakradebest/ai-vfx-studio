"""Builds a finished shot from an exported scene: an object that slides behind the real wall and comes out again.

    blender -b --python examples/make_demo_scene.py -- examples/courtyard/scene demo.blend [frames to render...]

The add-on is loaded from this repository, so it does not have to be installed.
"""

import os
import sys

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "blender_addon"))
import vfx_tracking_studio as addon  # noqa: E402
from vfx_tracking_studio import exchange, importer  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
if not hasattr(bpy.types.Scene, "vfxts"):
    addon.register()
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
sc = bpy.context.scene
folder = os.path.abspath(args[0])
bpy.ops.vfxts.import_project(filepath=os.path.join(folder, "scene.json"))
man, root = exchange.load(folder)

wall = importer.find(bpy.data.objects, man, "occluder:" + man["masks"][0]["id"])
corners = [wall.matrix_world @ v.co for v in wall.data.vertices]
sc.frame_set((sc.frame_start + sc.frame_end) // 2)
cam = sc.camera.matrix_world.copy()
to_cam = cam.inverted()
left, right = min(corners, key=lambda p: (to_cam @ p).x), max(corners, key=lambda p: (to_cam @ p).x)
side = (right - left)
side.z = 0
away = (sum(corners, Vector()) / len(corners) - cam.translation)
away.z = 0
size = side.length * 0.28
base = min(c.z for c in corners)
bpy.ops.mesh.primitive_monkey_add(size=size * 2)
ob = bpy.context.object
ob.name = "Virtual object"
bpy.ops.object.shade_smooth()
ob.modifiers.new("Subdivision", "SUBSURF").render_levels = 2
mid = (left + right) / 2
mid.z = base + size * 1.1 + 0.35
for f, k in ((sc.frame_start, -1.0), (sc.frame_end, 1.0)):
    ob.location = mid + side * k + away.normalized() * side.length * 0.55
    ob.keyframe_insert("location", frame=f)
ob.rotation_euler = (0, 0, (-away).to_track_quat("-Y", "Z").to_euler().z)
mat = bpy.data.materials.new("Copper")
mat.use_nodes = True
b = mat.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (0.9, 0.42, 0.12, 1)
b.inputs["Metallic"].default_value = 0.6
b.inputs["Roughness"].default_value = 0.35
ob.data.materials.append(mat)
sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sun.data.energy = 4
sun.rotation_euler = (0.7, 0.3, 0.4)
sc.collection.objects.link(sun)
w = sc.world or bpy.data.worlds.new("World")
sc.world = w
w.use_nodes = True
w.node_tree.nodes["Background"].inputs[0].default_value = (0.6, 0.65, 0.7, 1)
sc.render.engine = "CYCLES"
sc.cycles.samples = 24
sc.render.image_settings.file_format = "PNG"
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args[1]))
for f in args[2:]:
    sc.frame_set(int(f))
    sc.render.filepath = os.path.splitext(os.path.abspath(args[1]))[0] + "_%04d.png" % int(f)
    bpy.ops.render.render(write_still=True)
