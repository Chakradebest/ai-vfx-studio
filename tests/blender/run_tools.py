"""Runs inside Blender: physics on a filmed box that moves, jelly, light, breaking the ground, signs on walls, paint and the video output.

blender -b --factory-startup --python run_tools.py -- <addon parent> <scene.json> <out.json> <folder>
"""
import json
import os
import sys
import traceback

import bpy
import numpy as np
from mathutils import Vector

addon_dir, scene_json, out, folder = sys.argv[sys.argv.index("--") + 1:]
res = {}


def at(ob):
    return np.array(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world)


try:
    sys.path.insert(0, addon_dir)
    import vfx_tracking_studio as addon
    from vfx_tracking_studio import exchange, extras, importer, light, model, moves, people, rubble
    addon.register()
    C, sc = bpy.context, bpy.context.scene
    bpy.ops.vfxts.import_project(filepath=scene_json)
    man, root = exchange.load(scene_json)
    box = moves.objects(sc)[0]
    res["moving"] = [box.name, len(box.data.polygons)]
    sc.frame_set(1)
    a = at(box)
    sc.frame_set(60)
    res["way"] = float(np.linalg.norm(at(box)[:3, 3] - a[:3, 3]))
    # Light and shadows.
    bpy.ops.vfxts.match_light()
    sun = light._sun(man)
    res["light"] = [sc.render.engine, sun is not None, sc.vfxts.model_mode, all(o.is_shadow_catcher for o in model.objects(sc) + moves.objects(sc)), len(model.objects(sc))]
    # A block that rides along, a jelly beside it, and a post in the way.
    top = max(c[2] for c in box.bound_box)
    sc.frame_set(1)
    m = box.matrix_world.copy()
    size = float(max(box.dimensions))

    def put(p, s, name):
        bpy.ops.mesh.primitive_cube_add(size=s, location=p)
        C.object.name = name
        return C.object

    rider = put(m @ Vector((0.0, -0.18 * size, top + 0.11 * size)), 0.2 * size, "Rider")
    jelly = put(m @ Vector((0.0, 0.18 * size, top + 0.3 * size)), 0.2 * size, "Jelly")
    jelly.vfxts_physics.kind = "JELLY"
    sc.frame_set(38)
    ahead = Vector(at(box)[:3, 3])
    sc.frame_set(1)
    post = put(ahead + Vector((0, 0, 0.45 * size)), 0.1 * size, "Post")
    post.scale.z = 9
    C.view_layer.update()
    res["physics"] = list(bpy.ops.vfxts.physics())
    sc.frame_set(1)
    before = np.linalg.inv(at(box)) @ at(rider)
    keep = at(post)
    sc.frame_set(60)
    after = np.linalg.inv(at(box)) @ at(rider)
    j = np.linalg.inv(at(box)) @ at(jelly)
    res["slip"] = float(np.linalg.norm((after - before)[:2, 3]) / size)
    res["rides"] = float(after[2, 3] / size)
    res["jelly"] = [float(j[2, 3] / size), [k.name for k in jelly.data.shape_keys.key_blocks]]
    now = at(post)
    res["post"] = [float(np.linalg.norm(now[:3, 3] - keep[:3, 3]) / size), float(np.degrees(np.arccos(np.clip(now[2, 2] / np.linalg.norm(now[:3, 2]), -1, 1))))]
    start = np.array(rider["vfxts_start"]).reshape(4, 4)
    bpy.ops.vfxts.no_physics()
    C.view_layer.update()
    res["back"] = float(np.abs(np.array(rider.matrix_world) - start).max())
    res["cleared"] = [rider.rigid_body is None, box.rigid_body is None, jelly.data.shape_keys is None, not any(o.get("vfxts_core") for o in bpy.data.objects)]
    for o in (rider, jelly, post):
        bpy.data.objects.remove(o)
    # Somebody who was cut out: boxes that walk.
    res["people"] = len(people.objects(sc))
    # The ground breaks.
    sc.frame_set(20)
    cam = sc.camera.matrix_world.translation
    spot = Vector((cam.x + 0.2, cam.y, 0)) + (sc.camera.matrix_world.to_3x3() @ Vector((0, 0, -1))) * 3.2
    spot.z = 0
    rubble.make(C, man, spot, (0, 0, 1), 0.7, "BALL")
    parts = [o for o in rubble.objects(sc) if o["vfxts_break"] == "piece"]
    sc.frame_set(19)
    hidden = all(o.hide_render for o in parts)
    toward = Vector((cam.x - spot.x, cam.y - spot.y, 0)).normalized()
    pin = put(spot + toward * 1.3 + Vector((0, 0, 0.21)), 0.11, "Pin")  # tall and thin, so it falls if the ground is not calm
    pin.scale.z = 0.42 / 0.11
    C.view_layer.update()
    sc.frame_set(1)
    bpy.ops.vfxts.physics()
    sc.frame_set(19)
    q = at(pin)
    res["stands"] = [float(q[2, 2] / np.linalg.norm(q[:3, 2])), float(np.linalg.norm(q[:2, 3] - np.array(spot + toward * 1.3)[:2]))]
    p0 = np.array([at(o)[:3, 3] for o in parts])
    sc.frame_set(45)
    p1 = np.array([at(o)[:3, 3] for o in parts])
    ball = next(o for o in rubble.objects(sc) if o["vfxts_break"] == "ball")
    uv = np.concatenate([[tuple(q.uv) for q in o.data.uv_layers["Footage"].data] for o in parts])
    res["break"] = {"pieces": len(parts), "hidden": hidden, "shown": not any(o.hide_render for o in parts), "moved": float(np.linalg.norm(p1 - p0, axis=1).max()), "ball": float(at(ball)[2, 3]), "deepest": float(p1[:, 2].min()),
                    "uv": [float(uv.min()), float(uv.max())]}
    bpy.ops.vfxts.no_physics()
    bpy.data.objects.remove(pin)
    ident = parts[0]["vfxts_break_id"]
    bpy.ops.vfxts.unbreak(ident=ident)
    res["whole"] = len(rubble.objects(sc)) == 0 and not any(m.type == "MASK" for o in model.objects(sc) for m in o.modifiers)
    # A sign on the wall hangs flat on it and faces the room.
    sc.frame_set(30)
    c = sc.camera
    f = c.data.view_frame(scene=sc)
    y = max(p.y for p in f) * 0.75
    way = (c.matrix_world.to_3x3() @ Vector((min(p.x for p in f) * 0.2, y, f[0].z))).normalized()
    sign = extras.add(C, "TEXT", "Hi")
    res["sign"] = [importer.place(C, sign, c.matrix_world.translation, way)[0], abs(float((sign.matrix_world.to_3x3().normalized() @ Vector((0, 0, 1))).z)),
                   float((sign.matrix_world.to_3x3().normalized() @ Vector((0, 0, 1))).dot(c.matrix_world.translation - sign.matrix_world.translation))]
    # Paint.
    wall = max((o for o in model.objects(sc) if o.get("vfxts_kind") not in model.GROUND), key=lambda o: len(o.data.polygons))
    pic = bpy.data.images.new("Pic", 64, 32)
    new = extras.paint(C, man, wall, pic, True)
    res["paint"] = [not new.is_shadow_catcher and not new.hide_render, len(new.data.uv_layers["Paint"].data) == len(wall.data.loops)]
    # The sun by hand, and the light as a file.
    extras.aim(sc, man, (0, 0, 2), (1, 0, 0))
    d = sun.rotation_euler.to_matrix()
    res["aim"] = [round(float(v), 3) for v in d @ Vector((0, 0, 1))]
    extras.save_hdri(sc, man, root, os.path.join(folder, "light.hdr"))
    res["hdri"] = os.path.getsize(os.path.join(folder, "light.hdr"))
    sc.vfxts.weather = "CLOUDY"
    res["cloudy"] = sun.data.angle > 0.5
    # A video file next to the footage, never over an existing one.
    video = os.path.join(folder, "clip.mp4")
    open(video, "w").close()
    a = extras.video_path(video, sc)
    open(a, "w").close()
    res["names"] = [os.path.basename(a), os.path.basename(extras.video_path(video, sc))]
    extras.output(sc, a, False)
    res["output"] = [sc.render.image_settings.file_format, sc.render.ffmpeg.format]
    for w in ("FAST", "RENDER", "SCENE"):
        bpy.ops.vfxts.view(what=w)
    mine = bpy.data.objects.new("Mine", None)
    sc.collection.objects.link(mine)
    extras.remove_all(sc)
    res["removed"] = [not any(importer.TAG in o for o in sc.objects), "Mine" in sc.objects, sc.vfxts.path]
    res["ok"] = True
except Exception:
    res["ok"], res["error"] = False, traceback.format_exc()
json.dump(res, open(out, "w"), default=float)
