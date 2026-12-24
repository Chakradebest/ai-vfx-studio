"""Runs inside Blender: places still markers on the footage by clicking, renders the shot and reports where they were put.

blender -b --factory-startup --python run_lock.py -- <addon parent> <scene.json> <request.json> <folder>
"""
import json
import os
import sys
import traceback

import bpy
import numpy as np
from mathutils import Vector

addon_dir, scene_json, request, folder = sys.argv[sys.argv.index("--") + 1:]
res = {}
try:
    sys.path.insert(0, addon_dir)
    import vfx_tracking_studio as addon
    from vfx_tracking_studio import exchange, importer, surface
    addon.register()
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    sc = bpy.context.scene
    bpy.ops.vfxts.import_project(filepath=scene_json)
    man, root = exchange.load(scene_json)
    want = json.load(open(request))
    with np.load(os.path.join(root, man["points"]["file"])) as z:
        xyz = z["xyz"]
    sc.frame_set(want["frame"])
    cam, c = sc.camera, man["camera"]
    frame = [cam.matrix_world @ v for v in cam.data.view_frame(scene=sc)]  # right top, right bottom, left bottom, left top
    eye = cam.matrix_world.translation.copy()
    res["kinds"], res["feet"] = [], []

    def ray(u, v):
        x, y = u / c["width"], v / c["height"]
        return (frame[3] + (frame[0] - frame[3]) * x + (frame[2] - frame[3]) * y) - eye

    for k, (u, v) in enumerate(want["clicks"]):
        at, normal, kind, _ = surface.surface_at(xyz, eye, ray(u, v), importer.has_floor(man))
        res["kinds"].append(kind)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=float(np.linalg.norm(at - np.array(eye))) * 0.0075, location=at, segments=24, ring_count=12)
        m = bpy.data.materials.new("m%d" % k)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        em, out = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
        em.inputs["Color"].default_value = (*want["colors"][k], 1)
        nt.links.new(em.outputs[0], out.inputs[0])
        bpy.context.object.data.materials.append(m)
    # The operator's own function, on a normal object: it must stand on the surface and keep a sensible size.
    bpy.ops.mesh.primitive_cube_add(size=1, location=(3, -2, 9))
    cube = bpy.context.object
    res["placed"], _ = importer.place(bpy.context, cube, eye, ray(*want["clicks"][0]))
    foot = min((cube.matrix_world @ Vector(b)).z for b in cube.bound_box)
    res["foot"], res["size"] = foot, max(cube.dimensions) / (cube.location - eye).length
    importer.shadow_floor(bpy.context, man, cube)
    importer.shadow_floor(bpy.context, man, cube)
    res["shadow_floors"] = sum(o.is_shadow_catcher for o in bpy.data.objects)
    for o in [cube] + [o for o in bpy.data.objects if o.is_shadow_catcher]:
        bpy.data.objects.remove(o)
    for x in sc.vfxts.layers:
        x.mode = "OFF"
    r = sc.render
    r.engine = "CYCLES"
    sc.cycles.samples = 16
    sc.cycles.use_denoising = False
    r.threads_mode, r.threads = "FIXED", 6
    r.image_settings.file_format = "PNG"
    for f in want["frames"]:
        sc.frame_set(f)
        r.filepath = os.path.join(folder, "lock_%06d.png" % f)
        bpy.ops.render.render(write_still=True)
    res["ok"] = True
except Exception:
    res["ok"], res["error"] = False, traceback.format_exc()
json.dump(res, open(os.path.join(folder, "lock.json"), "w"))
