# SPDX-License-Identifier: GPL-3.0-or-later
"""Adding things, painting buildings, light by hand, and the finished video."""

import math
import os

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import exchange, importer, light, link, model

ITEMS = [("CUBE", "Block", "MESH_CUBE"), ("BALL", "Ball", "MESH_UVSPHERE"), ("CYLINDER", "Cylinder", "MESH_CYLINDER"), ("CONE", "Cone", "MESH_CONE"), ("CARD", "Card", "MESH_PLANE"),
         ("MONKEY", "Monkey", "MESH_MONKEY"), ("TEXT", "Text", "FONT_DATA"), ("COPY", "Copy of my object", "DUPLICATE")]


def add(context, kind, text="Text", source=None):
    """A new object of the user's own, about as large as fits the picture."""
    man, _ = exchange.load(bpy.path.abspath(context.scene.vfxts.path))
    s = 0.12 * man["scene"]["typical_distance"]
    if kind == "COPY":
        ob = source.copy()
        if source.data:
            ob.data = source.data.copy()
        context.collection.objects.link(ob)
        ob.animation_data_clear()
    elif kind == "TEXT":
        c = bpy.data.curves.new("Text", "FONT")
        c.body, c.align_x, c.size, c.extrude, c.bevel_depth = text or "Text", "CENTER", s, 0.06 * s, 0.008 * s
        ob = bpy.data.objects.new(text[:30] or "Text", c)
        context.collection.objects.link(ob)
        ob.rotation_euler = (math.pi / 2, 0, 0)
    else:
        op = {"CUBE": lambda: bpy.ops.mesh.primitive_cube_add(size=s), "BALL": lambda: bpy.ops.mesh.primitive_uv_sphere_add(radius=s / 2, segments=48, ring_count=24),
              "CYLINDER": lambda: bpy.ops.mesh.primitive_cylinder_add(radius=s / 2, depth=s, vertices=64), "CONE": lambda: bpy.ops.mesh.primitive_cone_add(radius1=s / 2, depth=s, vertices=64),
              "CARD": lambda: bpy.ops.mesh.primitive_cube_add(size=1), "MONKEY": lambda: bpy.ops.mesh.primitive_monkey_add(size=s)}[kind]
        if context.object and context.object.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        op()
        ob = context.active_object
        if kind == "CARD":
            ob.scale = (s, 0.02 * s, 0.7 * s)
            bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
            ob.name = "Card"
        ob.location = (0, 0, 0)
        if kind in {"BALL", "MONKEY"} or kind in {"CYLINDER", "CONE"}:
            for p in ob.data.polygons:
                p.use_smooth = kind in {"BALL", "MONKEY"} or len(p.vertices) == 4 or kind == "CONE" and len(p.vertices) == 3
    if ob.type != "EMPTY" and ob.data is not None and hasattr(ob.data, "materials") and not len(ob.data.materials):
        m = bpy.data.materials.new(ob.name)
        m.use_nodes = True
        b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if b:
            b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value = (0.8, 0.23, 0.05, 1), 0.45
        ob.data.materials.append(m)
    for o in context.selected_objects:
        o.select_set(False)
    ob.select_set(True)
    context.view_layer.objects.active = ob
    ob["vfxts_base"] = [x for r in ob.rotation_euler.to_matrix() for x in r]
    return ob


# --- paint -----------------------------------------------------------------------
def _way_round(p, mid):
    """How far along the outline of a building places lie, seen from above: a function of their direction from the middle, and the whole length."""
    from mathutils.geometry import convex_hull_2d
    q = p[np.random.default_rng(0).permutation(len(p))[:6000], :2] - mid[:2]
    far = np.linalg.norm(q, axis=1)
    q = q[far <= np.percentile(far, 99.3)]
    h = q[convex_hull_2d([tuple(v) for v in q])]
    t = np.linspace(0, 1, 40, endpoint=False)[:, None]
    line = np.concatenate([a + (b - a) * t for a, b in zip(h, np.roll(h, -1, 0))])
    a = np.arctan2(line[:, 1], line[:, 0])
    line = line[np.argsort(a)]
    a = np.sort(a)
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    whole = way[-1] + np.linalg.norm(line[0] - line[-1])
    return lambda x: np.interp((x + np.pi) % (2 * np.pi) - np.pi, np.r_[a - 2 * np.pi, a, a + 2 * np.pi], np.r_[way - whole, way, way + whole]), whole


def paint(context, man, ob, image, around=True, strength=0.9, mask=None):
    """A picture on a building, like paint: it follows the shape and keeps the light and dirt of the footage."""
    scene = context.scene
    clip = importer.find(bpy.data.movieclips, man, "plate")
    role = "paint:" + ob.name
    me = ob.data.copy()
    top = importer.collection(scene, man, "root", "VFX %s" % man["project"]["name"])
    new = importer._object(man, role, "Paint on " + ob.name, me, importer.collection(scene, man, "paint", "Paint", top))
    new.matrix_world = ob.matrix_world.copy()
    if ob.animation_data and ob.animation_data.action:
        new.parent, new.matrix_parent_inverse = ob, ob.matrix_world.inverted()
        new.matrix_world = ob.matrix_world.copy()
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    m = np.array(ob.matrix_world)
    p = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    lo, hi = np.percentile(p, 1, axis=0), np.percentile(p, 99, axis=0)
    size = hi - lo
    # A hair in front of the real surface.
    nv = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("normal", nv)
    s = float(np.cbrt(abs(np.linalg.det(m[:3, :3])))) or 1.0
    me.vertices.foreach_set("co", (co.reshape(-1, 3) + nv.reshape(-1, 3) * 0.004 * float(size.max()) / s).astype(np.float32).ravel())
    while me.uv_layers:
        me.uv_layers.remove(me.uv_layers[0])
    idx = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", idx)
    q = p[idx]
    mid = (lo + hi) / 2
    high = max(float(size[2]), 1e-6)
    aspect = image.size[0] / max(1, image.size[1])
    if around:
        a = np.arctan2(q[:, 1] - mid[1], q[:, 0] - mid[0])
        cam = scene.camera.matrix_world.translation
        front = math.atan2(cam.y - mid[1], cam.x - mid[0])  # the middle of the picture faces the camera
        along, length = _way_round(p, mid)
        times = max(1, round(length / (high * aspect)))
        u = ((along(a) - along(np.array([front]))[0]) / length + 0.5) % 1.0 * times
        starts = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get("loop_start", starts)
        total = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get("loop_total", total)
        of = np.repeat(np.arange(len(starts)), total)
        big = np.maximum.reduceat(u, starts)[of]
        u = np.where(big - u > times / 2, u + times, u)  # faces across the seam
    else:
        cam = scene.camera.matrix_world.translation
        d = np.array([cam.x - mid[0], cam.y - mid[1]])
        side = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
        t = (q[:, :2] - mid[:2]) @ side
        u = t / max(np.ptp(t), 1e-6) + 0.5
    v = (q[:, 2] - lo[2]) / high
    me.uv_layers.new(name="Paint").data.foreach_set("uv", np.stack([u, v], 1).astype(np.float32).ravel())
    mat = importer.find(bpy.data.materials, man, role) or importer.tag(bpy.data.materials.new("Paint on " + ob.name), man, role)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    o, e, pic, foot, win, bw, div, mul, blend = (nt.nodes.new(k) for k in ("ShaderNodeOutputMaterial", "ShaderNodeEmission", "ShaderNodeTexImage", "ShaderNodeTexImage", "ShaderNodeTexCoord", "ShaderNodeRGBToBW",
                                                                          "ShaderNodeMath", "ShaderNodeVectorMath", "ShaderNodeMix"))
    pic.image, pic.extension = image, "REPEAT"
    im = importer.find(bpy.data.images, man, "plate-image")
    if im is None:
        im = importer.tag(bpy.data.images.load(bpy.path.abspath(clip.filepath), check_existing=False), man, "plate-image")
        im.source = "MOVIE" if man["plate"]["kind"] == "movie" else "SEQUENCE"
    t = man["timing"]
    foot.image, foot.extension = im, "EXTEND"
    foot.image_user.frame_duration = t["frame_count"]
    foot.image_user.frame_start = t["frame_start"]
    foot.image_user.frame_offset = clip.frame_offset if man["plate"]["kind"] == "movie" else t["frame_start"] - 1
    foot.image_user.use_auto_refresh = True
    # How bright this place is in the footage, against how bright the building usually is.
    usual = 0.3
    if "Color" in ob.data.color_attributes:
        c = np.empty(len(ob.data.vertices) * 4, np.float32)
        ob.data.color_attributes["Color"].data.foreach_get("color", c)
        usual = max(0.02, float(np.median(c.reshape(-1, 4)[:, :3] @ [0.2126, 0.7152, 0.0722])))
    div.operation, div.inputs[1].default_value = "DIVIDE", usual / 0.8
    mul.operation = "SCALE"
    blend.data_type = "RGBA"
    blend.inputs["Factor"].default_value = strength
    blend.name = "Strength"
    nt.links.new(win.outputs["Window"], foot.inputs[0])
    nt.links.new(foot.outputs[0], bw.inputs[0])
    nt.links.new(bw.outputs[0], div.inputs[0])
    nt.links.new(pic.outputs[0], mul.inputs[0])
    nt.links.new(div.outputs[0], mul.inputs["Scale"])
    nt.links.new(foot.outputs[0], blend.inputs[6])
    nt.links.new(mul.outputs[0], blend.inputs[7])
    nt.links.new(blend.outputs[2], e.inputs[0])
    # Seen almost edge-on the measured surface is ragged. There the building itself is shown.
    clear, mix, face, keep = (nt.nodes.new(k) for k in ("ShaderNodeBsdfTransparent", "ShaderNodeMixShader", "ShaderNodeLayerWeight", "ShaderNodeMapRange"))
    keep.inputs["From Min"].default_value, keep.inputs["From Max"].default_value = 0.93, 0.82
    nt.links.new(face.outputs["Facing"], keep.inputs["Value"])
    amount = keep.outputs[0]
    if mask is not None:  # and never outside its own cut-out
        cut, both = nt.nodes.new("ShaderNodeTexImage"), nt.nodes.new("ShaderNodeMath")
        cut.image, cut.extension, both.operation = mask, "EXTEND", "MULTIPLY"
        cut.image_user.frame_duration, cut.image_user.frame_start, cut.image_user.frame_offset = t["frame_count"], t["frame_start"], t["frame_start"] - 1
        cut.image_user.use_auto_refresh = True
        nt.links.new(win.outputs["Window"], cut.inputs[0])
        nt.links.new(cut.outputs[0], both.inputs[0])
        nt.links.new(amount, both.inputs[1])
        amount = both.outputs[0]
    nt.links.new(amount, mix.inputs[0])
    nt.links.new(clear.outputs[0], mix.inputs[1])
    nt.links.new(e.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], o.inputs[0])
    me.materials.clear()
    me.materials.append(mat)
    me.polygons.foreach_set("material_index", np.zeros(len(me.polygons), np.int32))
    me.update()
    new.is_shadow_catcher = new.is_holdout = new.hide_render = False
    new.visible_shadow = False
    return new


def paints(scene):
    return [o for o in scene.objects if ":paint:" in str(o.get(importer.TAG, ""))]


# --- light -------------------------------------------------------------------------
def weather(scene, man, kind):
    """VIDEO: as measured. SUNNY and CLOUDY: another sky over the same place."""
    d = man.get("light") or light.SOFT
    sun = light._sun(man)
    if sun is None:
        return
    top = max(max(d["sun"]), 1e-6)
    sky = max(max(d["sky"]), 1e-6)
    energy, angle, k = {"VIDEO": (top, d.get("softness", 0.53), sky), "SUNNY": (max(top, 2.2 * math.pi * sky), 0.53, 0.8 * sky), "CLOUDY": (0.12 * top + 0.3 * sky, 50.0, 1.25 * sky)}[kind]
    sun.data.energy, sun.data.angle = energy, math.radians(angle)
    n = scene.world.node_tree.nodes.get("Sky light") if scene.world and scene.world.node_tree else None
    if n:
        n.inputs[1].default_value = k


def aim(scene, man, top, ground):
    """Turn the sun so that the shadow of a point falls on another point."""
    sun = light._sun(man)
    d = Vector(top) - Vector(ground)
    if sun is None or d.length < 1e-6 or d.z <= 0:
        return False
    sun.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    return True


def save_hdri(scene, man, root, path):
    """The light as one picture: the surroundings from the footage with the sun in them."""
    d = man.get("light") or {}
    w, h = 2048, 1024
    if d.get("surroundings"):
        src = bpy.data.images.load(exchange.safe_join(root, d["surroundings"]), check_existing=False)
        src.colorspace_settings.name = "Non-Color"
        src.scale(w, h)
        px = np.empty(w * h * 4, np.float32)
        src.pixels.foreach_get(px)
        px = px.reshape(h, w, 4)
        bpy.data.images.remove(src)
    else:
        px = np.ones((h, w, 4), np.float32) * 0.5
    sun = light._sun(man)
    if sun is not None:
        to = np.array(sun.matrix_world.to_3x3() @ Vector((0, 0, 1)))
        lon, lat = np.meshgrid(np.pi - (np.arange(w) + 0.5) / w * 2 * np.pi, (np.arange(h) + 0.5) / h * np.pi - np.pi / 2)
        c = np.cos(lat) * np.cos(lon) * to[0] + np.cos(lat) * np.sin(lon) * to[1] + np.sin(lat) * to[2]
        half = max(sun.data.angle / 2, math.radians(0.6))
        on = c > math.cos(half)
        px[on, :3] += np.array(sun.data.color) * sun.data.energy / (2 * math.pi * (1 - math.cos(half)))
    im = bpy.data.images.new("Light of the footage", w, h, float_buffer=True)
    px[..., 3] = 1
    im.pixels.foreach_set(px.ravel())
    im.filepath_raw, im.file_format = path, "HDR"
    im.save()
    bpy.data.images.remove(im)


# --- the finished video ----------------------------------------------------------------
def video_path(video, scene):
    """A new file next to the footage. Nothing is ever overwritten."""
    folder, name = (os.path.dirname(video), os.path.splitext(os.path.basename(video))[0]) if video else (os.path.expanduser("~"), scene.name)
    if not os.access(folder, os.W_OK):
        folder = os.path.expanduser("~")
    n = 1
    while True:
        p = os.path.join(folder, "%s with 3D%s.mp4" % (name, "" if n == 1 else " %d" % n))
        if not os.path.exists(p):
            return p
        n += 1


def _strips(ed):
    return ed.strips if hasattr(ed, "strips") else ed.sequences


def sound(scene, man, video):
    """The sound of the footage, in step with the picture."""
    ed = scene.sequence_editor or scene.sequence_editor_create()
    for s in [s for s in _strips(ed) if s.name.startswith("Sound of the footage")]:
        _strips(ed).remove(s)
    if not video or not os.path.isfile(video):
        return False
    first = man["source"]["first_frame"]
    start = man["timing"]["frame_start"]
    try:
        s = _strips(ed).new_sound("Sound of the footage", video, 1, start - first)
    except RuntimeError:
        return False
    if s.frame_final_duration <= 1:  # a video without sound
        _strips(ed).remove(s)
        return False
    if first:
        s.frame_final_start = start
    s.frame_final_end = min(s.frame_final_end, start + man["timing"]["frame_count"])
    return True


def output(scene, path, has_sound):
    r = scene.render
    r.filepath = path
    r.use_file_extension = True
    f = r.image_settings
    if hasattr(f, "media_type"):
        f.media_type = "VIDEO"
    f.file_format = "FFMPEG"
    r.ffmpeg.format, r.ffmpeg.codec, r.ffmpeg.constant_rate_factor, r.ffmpeg.ffmpeg_preset = "MPEG4", "H264", "HIGH", "GOOD"
    r.ffmpeg.audio_codec = "AAC" if has_sound else "NONE"
    r.ffmpeg.audio_bitrate = 192


def link_of(root):
    import json
    try:
        with open(os.path.join(root, exchange.LINK_NAME), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def remove_all(scene):
    """Take the footage and everything that came with it out. The user's own objects stay."""
    from . import physics
    if scene.rigidbody_world:
        physics.clear(scene)
    for o in [o for o in scene.objects if importer.TAG in o or o.get("vfxts_core")]:
        bpy.data.objects.remove(o)
    for c in [c for c in bpy.data.collections if importer.TAG in c and not c.all_objects]:
        bpy.data.collections.remove(c)
    if scene.world and importer.TAG in scene.world:
        scene.world = None
    from . import compositor
    tree = compositor._tree(scene)
    if tree:
        compositor._clear(tree)
    st = scene.vfxts
    st.path = st.summary = st.verified = ""
    st.layers.clear()
    st.has_model = st.old_export = False


__all__ = ["ITEMS", "add", "aim", "link", "model", "output", "paint", "paints", "remove_all", "save_hdri", "sound", "video_path", "weather", "Matrix"]
