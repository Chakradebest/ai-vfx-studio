# SPDX-License-Identifier: GPL-3.0-or-later
"""Things in the footage that move by themselves: a mesh with their real shape on their real way through the scene."""

import os

import bpy
import numpy as np
from mathutils import Matrix

from . import compat, exchange, importer, model


def objects(scene=None):
    return [o for o in (scene or bpy.context.scene).objects if ":move:" in str(o.get(importer.TAG, ""))]


def import_moves(scene, man, root):
    out, keep = [], set()
    ms = man.get("moves") or []
    if ms:
        top = importer.collection(scene, man, "root", "VFX %s" % man["project"]["name"])
        top = importer.collection(scene, man, "moves", "Moving things", top)
    for d in ms:
        folder = d["folder"]
        with np.load(exchange.safe_join(root, folder + "/path.npz"), allow_pickle=False) as z:
            frames, mats = z["frames"], z["matrix"]
        with np.load(exchange.safe_join(root, folder + "/shape.npz"), allow_pickle=False) as z:
            vert, faces, still, uv, rgb, views = (z[k] for k in ("vertices", "faces", "still", "uv", "rgb", "views"))
        if mats.shape != (len(frames), 4, 4) or not np.isfinite(mats).all() or not len(frames) or not len(faces) or faces.min() < 0 or faces.max() >= len(vert):
            raise exchange.ManifestError(["the movement of %s is damaged. Mark it again" % d["name"]])
        mats_of = {}
        for i, f in enumerate(views):
            path = exchange.safe_join(root, "%s/stills/%06d.jpg" % (folder, int(f)))
            if os.path.exists(path):
                role = "move-still:%s:%d" % (d["id"], int(f))
                im = importer.find(bpy.data.images, man, role) or importer.tag(bpy.data.images.load(path, check_existing=False), man, role)
                im.filepath = path
                mats_of[i] = model.material(man, role, "%s, frame %d" % (d["name"], int(f)), im)
        plain = model.material(man, "still:none", "Not filmed")
        me = model.mesh(d["name"], vert, faces, still, uv, model.linear(rgb), mats_of, plain)
        ob = importer._object(man, "move:" + d["id"], d["name"], me, top)
        ob.parent = None
        ob.scale = (1, 1, 1)
        ob.rotation_mode = "QUATERNION"
        quats = np.array([Matrix(m.tolist()).to_quaternion() for m in mats])
        for i in range(1, len(quats)):
            if quats[i] @ quats[i - 1] < 0:
                quats[i] *= -1
        compat.set_curves(ob, d["name"], "location", frames, mats[:, :3, 3])
        compat.set_curves(ob, d["name"], "rotation_quaternion", frames, quats)
        ob.color = (1.0, 0.04, 0.04, 1)
        ob["vfxts_mask"] = d.get("mask", "")
        keep.add(ob.name)
        out.append(ob)
    for ob in objects(scene):
        if ob.name not in keep and str(ob.get(importer.TAG, "")).startswith(man["project"]["id"] + ":"):
            bpy.data.objects.remove(ob)
    model.set_mode(scene, scene.vfxts.model_mode)
    return out
