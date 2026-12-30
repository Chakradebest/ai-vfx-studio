# SPDX-License-Identifier: GPL-3.0-or-later
"""The reconstructed scene: one textured mesh per real object, sorted into collections, in the same place as the footage."""

import json
import os

import bpy
import numpy as np

from . import exchange, importer

LOOK = "VFX scene look"
GROUND = {"road", "pavement", "ground", "grass", "water", "floor", "rug", "hill"}
MODES = {"MODEL": "The scene is visible in the viewport and in renders",
         "HIDE_BEHIND": "Invisible in renders, but it hides your objects where the real scene is in front of them",
         "SHADOWS": "The footage shows it. It hides your objects behind it, catches their shadows and is seen in their reflections. Cycles only",
         "OFF": "Not rendered. Still visible in the viewport"}


def _look():
    """Shared by all materials: as filmed (the light is in the picture) or lit by the lamps of the Blender scene."""
    g = bpy.data.node_groups.get(LOOK)
    if g and "Catches shadows" in g.nodes:
        return g
    if g is None:
        g = bpy.data.node_groups.new(LOOK, "ShaderNodeTree")
    else:  # from an older version of the add-on
        g.nodes.clear()
        g.interface.clear()
    g.interface.new_socket(name="Color", in_out="INPUT", socket_type="NodeSocketColor")
    g.interface.new_socket(name="Shader", in_out="OUTPUT", socket_type="NodeSocketShader")
    a, b = g.nodes.new("NodeGroupInput"), g.nodes.new("NodeGroupOutput")
    e, d, m, v, r, p, x, o = (g.nodes.new(k) for k in ("ShaderNodeEmission", "ShaderNodeBsdfPrincipled", "ShaderNodeMixShader", "ShaderNodeValue", "ShaderNodeValue",
                                                      "ShaderNodeLightPath", "ShaderNodeMath", "ShaderNodeMath"))
    r.name = r.label = "Catches shadows"
    r.outputs[0].default_value = 0.0
    v.name = v.label = "Lit by lamps"
    v.outputs[0].default_value = 0.0
    d.inputs["Roughness"].default_value = 0.9
    for i, n in enumerate((a, v, e, d, m, b)):
        n.location = (i * 220, 0)
    for i, n in enumerate((p, r, x, o)):
        n.location = (i * 220, 300)
    g.links.new(a.outputs[0], e.inputs["Color"])
    g.links.new(a.outputs[0], d.inputs["Base Color"])
    # To catch shadows a surface must be lit by lamps, but only as the camera sees it. In mirrors and on other things it looks as filmed.
    x.operation, o.operation = "MULTIPLY", "MAXIMUM"
    g.links.new(p.outputs["Is Camera Ray"], x.inputs[0])
    g.links.new(r.outputs[0], x.inputs[1])
    g.links.new(x.outputs[0], o.inputs[0])
    g.links.new(v.outputs[0], o.inputs[1])
    g.links.new(o.outputs[0], m.inputs[0])
    g.links.new(e.outputs[0], m.inputs[1])
    g.links.new(d.outputs[0], m.inputs[2])
    g.links.new(m.outputs[0], b.inputs[0])
    return g


def set_lit(on):
    g = bpy.data.node_groups.get(LOOK)
    if g:
        g.nodes["Lit by lamps"].outputs[0].default_value = 1.0 if on else 0.0


def material(man, role, name, image=None):
    m = importer.find(bpy.data.materials, man, role)
    if m is None:
        m = importer.tag(bpy.data.materials.new(name), man, role)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out, look = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeGroup")
    look.node_tree = _look()
    if image:
        src = nt.nodes.new("ShaderNodeTexImage")
        src.image = image
        src.extension = "EXTEND"
    else:
        src = nt.nodes.new("ShaderNodeVertexColor")
        src.layer_name = "Color"
    src.location, look.location, out.location = (-400, 0), (-80, 0), (160, 0)
    nt.links.new(src.outputs["Color"], look.inputs[0])
    nt.links.new(look.outputs[0], out.inputs[0])
    return m


def linear(rgb):
    return np.concatenate([(rgb / 255.0) ** 2.2, np.ones((len(rgb), 1))], 1).astype(np.float32)


def mesh(name, vert, faces, still, uv, color, mats, plain):
    """A mesh whose every triangle shows the picture that was found for it."""
    idx = faces.reshape(-1)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(vert))
    me.vertices.foreach_set("co", np.asarray(vert, np.float32).ravel())
    me.loops.add(len(idx))
    me.loops.foreach_set("vertex_index", idx.astype(np.int32))
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, len(idx), 3, dtype=np.int32))
    slots = [s for s in np.unique(still) if s in mats]
    place = {s: k for k, s in enumerate(slots)}
    for s in slots:
        me.materials.append(mats[s])
    if len(slots) < len(np.unique(still)):
        me.materials.append(plain)
    me.polygons.foreach_set("material_index", np.array([place.get(s, len(slots)) for s in range(-1, int(still.max()) + 1)], np.int32)[still + 1])
    me.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    me.uv_layers.new(name="Picture").data.foreach_set("uv", (uv.reshape(-1, 2) / 65535.0).astype(np.float32).ravel())
    me.color_attributes.new("Color", "FLOAT_COLOR", "POINT").data.foreach_set("color", color.ravel())
    me.update(calc_edges=True)
    me.validate()
    return me


def objects(scene=None):
    """All meshes of the reconstructed scene."""
    return [o for o in (scene or bpy.context.scene).objects if ":model:" in str(o.get(importer.TAG, ""))]


def import_model(scene, man, root):
    d = man.get("model")
    if not d:
        return []
    with np.load(exchange.safe_join(root, d["file"]), allow_pickle=False) as z:
        vert, faces, owner, still, uv, rgb = (z[k] for k in ("vertices", "faces", "owner", "still", "uv", "rgb"))
    with open(exchange.safe_join(root, d["objects"]), encoding="utf-8") as f:
        desc = json.load(f)
    n = len(faces)
    if vert.ndim != 2 or vert.shape[1] != 3 or faces.shape != (n, 3) or uv.shape != (n, 3, 2) or len(owner) != n or len(still) != n or len(rgb) != len(vert) \
            or (n and (faces.min() < 0 or faces.max() >= len(vert))) or not np.isfinite(vert).all():
        raise exchange.ManifestError(["the scene model is damaged. Export it again"])
    top = importer.collection(scene, man, "root", "VFX %s" % man["project"]["name"])
    top = importer.collection(scene, man, "model", "Reconstructed scene", top)
    mats = {}
    for i, frame in enumerate(desc["views"]):
        path = exchange.safe_join(root, "%s/%06d.jpg" % (d["stills"], int(frame)))
        if not os.path.exists(path):
            continue
        im = importer.find(bpy.data.images, man, "still:%d" % frame)
        if im is None:
            im = importer.tag(bpy.data.images.load(path, check_existing=False), man, "still:%d" % frame)
        im.filepath = path
        mats[i] = material(man, "still:%d" % frame, "Frame %d" % frame, im)
    plain = material(man, "still:none", "Not filmed")
    color = linear(rgb)
    order = np.argsort(owner, kind="stable")
    ends = np.searchsorted(owner[order], [e["index"] for e in desc["objects"]] + [e["index"] + 1 for e in desc["objects"]]).reshape(2, -1)
    mode = scene.vfxts.model_mode
    out, keep = [], set()
    kinds = {}
    for e in desc["objects"]:
        kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
    for e, a, b in zip(desc["objects"], ends[0], ends[1]):
        j = order[a:b]
        if not len(j):
            continue
        used, idx = np.unique(faces[j], return_inverse=True)
        middle = np.array([e["center"][0], e["center"][1], e["bottom"]], np.float32)  # the origin stands on the ground, under the object
        me = mesh(e["name"], vert[used] - middle, idx.reshape(-1, 3), still[j], uv[j], color[used], mats, plain)
        coll = top
        if kinds[e["kind"]] > 1:
            coll = importer.collection(scene, man, "model-kind:" + e["kind"], e["kind"].capitalize() + ("es" if e["kind"].endswith(("s", "sh", "ch", "x")) else "s"), top)
        role = "model:" + e["id"]
        ob = importer._object(man, role, e["name"], me, coll)
        ob["vfxts_kind"] = e["kind"]
        ob.location, ob.rotation_euler, ob.scale = middle.tolist(), (0, 0, 0), (1, 1, 1)
        ob.color = (*[(int(e["color"][k:k + 2], 16) / 255) ** 2.2 for k in (1, 3, 5)], 1)
        out.append(ob)
        keep.add(ob.name)
    for ob in objects(scene):  # objects of an earlier build that no longer exist
        if ob.name not in keep and str(ob.get(importer.TAG, "")).startswith(man["project"]["id"] + ":"):
            old = ob.data
            bpy.data.objects.remove(ob)
            if old.users == 0:
                bpy.data.meshes.remove(old)
    set_mode(scene, mode)
    return out


def set_mode(scene, mode):
    from . import moves
    g = bpy.data.node_groups.get(LOOK)
    if g and "Catches shadows" in g.nodes:
        g.nodes["Catches shadows"].outputs[0].default_value = 1.0 if mode == "SHADOWS" else 0.0
    for ob in objects(scene) + moves.objects(scene):
        ob.is_holdout = mode == "HIDE_BEHIND"
        ob.is_shadow_catcher = mode == "SHADOWS"
        ob.hide_render = mode == "OFF"


def hit(context, origin, direction):
    """The first point of the reconstructed scene along a ray, as (position, normal), or None."""
    from mathutils import Vector

    from . import moves
    if not objects(context.scene) and not moves.objects(context.scene):
        return None
    dg = context.evaluated_depsgraph_get()
    o, d = Vector(origin), Vector(direction).normalized()
    for _ in range(24):  # look through the user's own objects
        ok, p, n, _, ob, _ = context.scene.ray_cast(dg, o, d)
        if not ok:
            return None
        if any(k in str(ob.original.get(importer.TAG, "")) for k in (":model:", ":move:")):
            return np.array(p), np.array(n if n.dot(d) < 0 else -n)
        o = p + d * max(1e-4, 1e-5 * p.length)
    return None
