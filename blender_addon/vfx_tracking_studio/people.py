# SPDX-License-Identifier: GPL-3.0-or-later
"""People that were cut out take room: a stack of invisible boxes walks where they walk, so that they push over what stands in their way."""

import bpy
import numpy as np

from . import compat, exchange, importer


def objects(scene=None):
    return [o for o in (scene or bpy.context.scene).objects if ":solid:" in str(o.get(importer.TAG, ""))]


def import_solids(scene, man, root):
    keep, n = set(), 0
    for m in man.get("masks") or []:
        if not m.get("solid"):
            continue
        with np.load(exchange.safe_join(root, m["solid"]), allow_pickle=False) as z:
            frames, middle, half, turn = z["frames"], z["middle"], z["half"], z["turn"]
        if middle.shape != (len(frames), len(half), 3) or len(turn) != len(frames) or not np.isfinite(middle).all() or not np.isfinite(half).all():
            raise exchange.ManifestError(["the place of %s is damaged. Cut it out again" % m["name"]])
        coll = importer.collection(scene, man, "root", "VFX %s" % man["project"]["name"])
        coll = importer.collection(scene, man, "solids", "Room that people take", coll)
        n += 1
        down = np.array([[0, 0, -100 * float(half.max())]])
        times = np.r_[frames[0] - 1, frames, frames[-1] + 1]  # while nobody is there, nobody is in the way
        for k, (a, b, c) in enumerate(half.tolist()):
            if k == len(half) - 1:  # feet push less than the legs above them, so things tip over instead of sliding along
                a, b = 0.4 * a, 0.4 * b
            me = bpy.data.meshes.new("%s body" % m["name"])
            me.from_pydata([(x * a, y * b, z * c) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], [],
                           [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)])
            ob = importer._object(man, "solid:%s:%d" % (m["id"], k), "%s body %d" % (m["name"], k + 1), me, coll)
            at = middle[:, k]
            compat.set_curves(ob, ob.name, "location", times, np.concatenate([at[:1] + down, at, at[-1:] + down]))
            compat.set_curves(ob, ob.name, "rotation_euler", times, np.stack([times * 0.0, times * 0.0, np.r_[turn[0], turn, turn[-1]]], 1))
            ob.hide_render, ob.display_type, ob.hide_select = True, "WIRE", True
            ob["vfxts_layer"] = m["id"]
            ob.hide_set(True)
            keep.add(ob.name)
    for ob in objects(scene):
        if ob.name not in keep:
            bpy.data.objects.remove(ob)
    return n
