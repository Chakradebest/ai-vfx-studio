"""Runs inside Blender: brings in the reconstructed scene, places an object on it, and reports what is there.

blender -b --factory-startup --python run_model.py -- <addon parent> <scene.json> <out.json>
"""
import json
import sys
import traceback

import bpy
import numpy as np

addon_dir, scene_json, out = sys.argv[sys.argv.index("--") + 1:]
res = {}
try:
    sys.path.insert(0, addon_dir)
    import vfx_tracking_studio as addon
    from vfx_tracking_studio import exchange, importer, model
    addon.register()
    sc = bpy.context.scene
    bpy.ops.vfxts.import_project(filepath=scene_json)
    res["automatic"] = len(model.objects(sc))
    bpy.ops.vfxts.import_part(part="MODEL")
    obs = model.objects(sc)
    res["objects"] = {o.name: [[float(x) for x in np.min([o.matrix_world @ v.co for v in o.data.vertices], 0)], [float(x) for x in np.max([o.matrix_world @ v.co for v in o.data.vertices], 0)],
                               len(o.data.polygons), len(o.data.materials)] for o in obs}
    res["images"] = sum(m.node_tree.nodes.get("Image Texture") is not None for o in obs for m in o.data.materials)
    blocks = len(bpy.data.objects), len(bpy.data.materials), len(bpy.data.images)
    obs[0].name = "My name"
    bpy.ops.vfxts.import_part(part="ALL")
    res["again"] = blocks == (len(bpy.data.objects), len(bpy.data.materials), len(bpy.data.images))
    res["kept_name"] = "My name" in bpy.data.objects
    sc.vfxts.model_mode = "HIDE_BEHIND"
    res["holdout"] = all(o.is_holdout and not o.hide_render for o in model.objects(sc))
    sc.vfxts.model_mode = "SHADOWS"
    res["shadows"] = all(o.is_shadow_catcher and not o.is_holdout for o in model.objects(sc))
    sc.vfxts.model_mode = "OFF"
    res["off"] = all(o.hide_render for o in model.objects(sc))
    # Look from the middle of the shot straight ahead: the object must stand on the model.
    man, root = exchange.load(scene_json)
    sc.frame_set((sc.frame_start + sc.frame_end) // 2)
    cam = sc.camera
    way = cam.matrix_world.to_quaternion() @ __import__("mathutils").Vector((0, 0, -1))
    first = model.hit(bpy.context, cam.matrix_world.translation, way)
    bpy.ops.mesh.primitive_cube_add(size=0.2)
    res["placed"] = importer.place(bpy.context, bpy.context.object, cam.matrix_world.translation, way)[0]
    res["gap"] = float(np.linalg.norm(np.array(bpy.context.object.location) - first[0]))
    res["ok"] = True
except Exception:
    res["ok"], res["error"] = False, traceback.format_exc()
json.dump(res, open(out, "w"))
