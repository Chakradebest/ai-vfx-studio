"""Runs inside Blender: blender -b --factory-startup --python run_import.py -- <addon parent> <scene.json> <out.json> <render dir>

Imports twice, checks projections, renders a cube behind and in front of the masked wall, and reports numbers.
"""
import json
import os
import sys
import traceback

import bpy
import numpy as np

addon_dir, scene_json, out_json, render_dir = sys.argv[sys.argv.index("--") + 1:]
res = {"version": list(bpy.app.version)}


def pixels(path):
    im = bpy.data.images.load(path)
    im.colorspace_settings.name = "Non-Color"
    a = np.empty(im.size[0] * im.size[1] * 4, np.float32)
    im.pixels.foreach_get(a)
    a = a.reshape(im.size[1], im.size[0], 4)[::-1, :, :3].copy()
    bpy.data.images.remove(im)
    return a


try:
    sys.path.insert(0, addon_dir)
    import vfx_tracking_studio as addon
    from vfx_tracking_studio import exchange, importer
    addon.register()
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    sc = bpy.context.scene
    res["import"] = list(bpy.ops.vfxts.import_project(filepath=scene_json))
    man, root = exchange.load(scene_json)
    res["verify"] = importer.verify(sc, man, root)
    tree = lambda: sc.compositing_node_group if hasattr(sc, "compositing_node_group") else sc.node_tree
    names = lambda: [n.name for n in tree().nodes]
    res["sheet_hidden"] = all(o.hide_viewport and o.hide_render for o in bpy.data.objects if ":occluder:" in str(o.get("vfxts", "")))
    res["distances"] = any(n.startswith("VFXTS Distances") for n in names())
    plain = any("Scene depth" in n for n in names())
    sc.vfxts.use_depth = True
    res["depth_nodes"] = [plain, any("Scene depth" in n for n in names())]
    sc.vfxts.use_depth = False
    mine = bpy.data.objects.new("My object", None)
    sc.collection.objects.link(mine)
    count = lambda: {k: len(getattr(bpy.data, k)) for k in ("objects", "collections", "cameras", "movieclips", "images", "meshes", "actions")}
    before = count()
    nodes = lambda: len((sc.compositing_node_group if hasattr(sc, "compositing_node_group") else sc.node_tree).nodes)
    n0 = nodes()
    res["update"] = list(bpy.ops.vfxts.import_part(part="ALL"))
    res["before"], res["after"] = before, count()
    res["nodes"] = [n0, nodes()]
    res["kept_user_object"] = "My object" in bpy.data.objects
    res["fps"] = sc.render.fps / sc.render.fps_base
    res["range"] = [sc.frame_start, sc.frame_end]
    res["layers"] = [(x.name, x.mode, x.has_distance) for x in sc.vfxts.layers]
    res["bg"] = [b.source for b in sc.camera.data.background_images]

    # A bright emissive cube placed on the line of sight through the wall, once behind it and once in front.
    frame = (sc.frame_start + sc.frame_end) // 2
    sc.frame_set(frame)
    cam = sc.camera
    occ = importer.find(bpy.data.objects, man, "occluder:" + man["masks"][0]["id"]) if man["masks"] and man["occluders"] else None
    if occ:
        center = sum((occ.matrix_world @ v.co for v in occ.data.vertices), cam.location * 0) / len(occ.data.vertices)
        eye = cam.matrix_world.translation.copy()
        # aim at the right edge of the wall so that part of the cube stays visible
        right = max((occ.matrix_world @ v.co for v in occ.data.vertices), key=lambda p: (cam.matrix_world.inverted() @ p).x)
        aim = center.lerp(right, 0.9)
        dist = (aim - eye).length
        mat = bpy.data.materials.new("Marker")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        em, mo = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
        em.inputs["Color"].default_value = (0, 1, 0, 1)
        nt.links.new(em.outputs[0], mo.inputs[0])
        bpy.ops.mesh.primitive_cube_add(size=1)
        cube = bpy.context.object
        cube.data.materials.append(mat)
        r = sc.render
        r.engine = "CYCLES"
        sc.cycles.samples = 4
        sc.cycles.use_denoising = False
        r.resolution_percentage = 50
        r.image_settings.file_format = "PNG"

        def shot(name, f, comp=True):
            sc.frame_set(f)
            r.filepath = os.path.join(render_dir, name + ".png")
            r.use_compositing = comp
            bpy.ops.render.render(write_still=True)
            return pixels(r.filepath)

        green = lambda a: (a[..., 1] > 0.6) & (a[..., 0] < 0.35) & (a[..., 2] < 0.35)

        def place(k):
            cube.location = eye + (aim - eye) * k
            cube.scale = (dist * 0.16 * k,) * 3

        areas = {}
        for name, k in (("behind", 1.5), ("front", 0.6)):
            place(k)
            areas[name] = int(green(shot(name, frame)).sum())
            sc.vfxts.layers[0].mode = "OFF"
            areas[name + "_no_mask"] = int(green(shot(name + "_open", frame)).sum())
            sc.vfxts.layers[0].mode = "DISTANCE"
        # geometry occluder instead of the mask
        place(1.5)
        sc.vfxts.layers[0].mode = "OFF"
        occ.hide_render = occ.hide_viewport = False
        areas["behind_geometry"] = int(green(shot("behind_geometry", frame)).sum())
        occ.hide_render = occ.hide_viewport = True
        if man["depth"]:
            sc.vfxts.use_depth = True
            areas["behind_depth"] = int(green(shot("behind_depth", frame)).sum())
            place(0.6)
            areas["front_depth"] = int(green(shot("front_depth", frame)).sum())
            sc.vfxts.use_depth = False
        sc.vfxts.layers[0].mode = "DISTANCE"
        res["areas"] = areas
        # The footage itself must arrive on the right frame: compare without any object.
        cube.hide_render = True
        for f in (sc.frame_start, frame, sc.frame_end):
            shot("plate_%06d" % f, f)
        res["plate_frames"] = [sc.frame_start, frame, sc.frame_end]
    res["ok"] = True
except Exception:
    res["ok"] = False
    res["error"] = traceback.format_exc()
with open(out_json, "w") as f:
    json.dump(res, f, indent=1)
