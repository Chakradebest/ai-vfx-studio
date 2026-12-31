"""Builds the second shot of the tutorial without a window: a sign on the wall, pins that somebody walks into, a painted pillar and the ground that breaks.

blender -b --factory-startup --python scripts/tutorial_walker.py -- <addon parent> <scene.json> <picture> <mask of the pillar> <out.blend>
"""

import sys

import bpy
import numpy as np
from mathutils import Vector

addon_dir, scene_json, picture, pillar, out = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, addon_dir)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.preferences.addon_enable(module="cycles")
import vfx_tracking_studio as addon  # noqa: E402
from vfx_tracking_studio import exchange, extras, importer, model, people, rubble  # noqa: E402

addon.register()
C, sc = bpy.context, bpy.context.scene
bpy.ops.vfxts.import_project(filepath=scene_json)
bpy.ops.vfxts.match_light()
man, root = exchange.load(scene_json)


def ray(x, y):
    """Through a place in the picture, 0 to 1 from the top left."""
    cam = sc.camera
    f = cam.data.view_frame(scene=sc)
    a, b, c, d = min(p.x for p in f), max(p.x for p in f), min(p.y for p in f), max(p.y for p in f)
    return cam.matrix_world.translation.copy(), (cam.matrix_world.to_3x3() @ Vector((a + (b - a) * x, d - (d - c) * y, f[0].z))).normalized()


def go(frame):
    sc.frame_set(frame)
    C.view_layer.update()


def color(ob, c, rough=0.35):
    b = next(n for n in ob.data.materials[0].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (*c, 1), rough


go(60)
sign = extras.add(C, "TEXT", "CAFE")
print(importer.place(C, sign, *ray(0.34, 0.22)))
color(sign, (0.05, 0.25, 0.1))
wall = min((o for o in model.objects(sc) if o.get("vfxts_kind") == "wall" and o.dimensions.z > 2 and max(o.dimensions[:2]) < 1.6), key=lambda o: (o.location - sc.camera.location).length)
extras.paint(C, man, wall, bpy.data.images.load(picture), True, mask=importer.find(bpy.data.images, man, "mask:" + pillar))
# Ten pins where somebody will walk in half a second.
where = []
for f in (60, 72):
    go(f)
    where.append(np.mean([o.matrix_world.translation for o in people.objects(sc)], 0))
d = where[1] - where[0]
d[2] = 0
d /= np.linalg.norm(d)
side = np.array([-d[1], d[0], 0])
for i in range(4):
    for j in range(i + 1):
        p = where[1] + d * i * 0.28 + side * (j - i / 2) * 0.28
        bpy.ops.mesh.primitive_cylinder_add(radius=0.055, depth=0.42, location=(p[0], p[1], 0.21), vertices=32)
        C.object.data.materials.append(sign.data.materials[0].copy())
        color(C.object, (0.9, 0.9, 0.88), 0.25)
        for q in C.object.data.polygons:
            q.use_smooth = len(q.vertices) == 4
go(96)
at = addon.spot(C, man, root, *ray(0.62, 0.72))
away = (Vector(at[0]) - sc.camera.matrix_world.translation).length
rubble.make(C, man, at[0], at[1], 0.15 * away, "BALL")
go(1)
print(bpy.ops.vfxts.physics())
sc.frame_start, sc.frame_end = 40, 120
bpy.ops.wm.save_as_mainfile(filepath=out)
