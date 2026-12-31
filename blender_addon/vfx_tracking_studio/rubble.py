# SPDX-License-Identifier: GPL-3.0-or-later
"""Breaking the filmed ground: it cracks into pieces that carry the real picture of it, with a pit below, and dust."""

import math

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

from . import importer, model

KEY = "vfxts_break"


def objects(scene=None):
    return [o for o in (scene or bpy.context.scene).objects if KEY in o]


def cells(seeds, border):
    """Voronoi cells of 2D seeds inside a convex border: a list of polygons."""
    out = []
    for s in seeds:
        poly = [np.array(p) for p in border]
        for j in np.argsort(np.linalg.norm(seeds - s, axis=1))[1:]:
            q = seeds[j]
            n, m = q - s, (q + s) / 2
            side = [float((p - m) @ n) for p in poly]
            if max(side) <= 0:
                if np.linalg.norm(q - s) > 2 * max(np.linalg.norm(p - s) for p in poly):
                    break
                continue
            new = []
            for a, b, da, db in zip(poly, poly[1:] + poly[:1], side, side[1:] + side[:1]):
                if da <= 0:
                    new.append(a)
                if (da < 0 < db) or (db < 0 < da):
                    new.append(a + (b - a) * da / (da - db))
            poly = new
            if len(poly) < 3:
                break
        if len(poly) >= 3:
            out.append(np.array(poly))
    return out


def _still(man, clip, frame):
    """The footage, standing still at one frame, as a picture for a material."""
    path = bpy.path.abspath(clip.filepath)
    im = bpy.data.images.load(path, check_existing=False)
    if man["plate"]["kind"] == "sequence":
        im.source = "SEQUENCE"
        return im, 1, frame - 1
    im.source = "MOVIE"
    return im, 1, frame - clip.frame_start + clip.frame_offset


def _ground_material(man, name, im, offset, tone):
    m = importer.tag(bpy.data.materials.new(name), man, "break-top:" + name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    t, e, d, x, o = (nt.nodes.new(k) for k in ("ShaderNodeTexImage", "ShaderNodeEmission", "ShaderNodeBsdfPrincipled", "ShaderNodeMixShader", "ShaderNodeOutputMaterial"))
    t.image = im
    t.image_user.frame_duration, t.image_user.frame_start, t.image_user.frame_offset = 1, 1, offset
    t.image_user.use_auto_refresh = True
    t.extension = "EXTEND"
    d.inputs["Roughness"].default_value = 0.9
    x.inputs[0].default_value = 0.35  # mostly as filmed, a little lit, so that turned pieces look turned
    nt.links.new(t.outputs[0], e.inputs[0])
    nt.links.new(t.outputs[0], d.inputs["Base Color"])
    nt.links.new(e.outputs[0], x.inputs[1])
    nt.links.new(d.outputs[0], x.inputs[2])
    nt.links.new(x.outputs[0], o.inputs[0])
    return m


def _earth(man, tone):
    m = importer.find(bpy.data.materials, man, "break-earth")
    if m is None:
        m = importer.tag(bpy.data.materials.new("Broken ground"), man, "break-earth")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o, d, n, r, b = (nt.nodes.new(k) for k in ("ShaderNodeOutputMaterial", "ShaderNodeBsdfPrincipled", "ShaderNodeTexNoise", "ShaderNodeValToRGB", "ShaderNodeBump"))
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 9, 9
    dark = [c * 0.35 for c in tone]
    r.color_ramp.elements[0].color, r.color_ramp.elements[0].position = (*dark, 1), 0.3
    r.color_ramp.elements[1].color, r.color_ramp.elements[1].position = (min(1, tone[0] * 0.95), min(1, tone[1] * 0.85), min(1, tone[2] * 0.72), 1), 0.72
    b.inputs["Strength"].default_value = 0.7
    d.inputs["Roughness"].default_value = 0.95
    nt.links.new(n.outputs[0], r.inputs[0])
    nt.links.new(r.outputs[0], d.inputs["Base Color"])
    nt.links.new(n.outputs[0], b.inputs["Height"])
    nt.links.new(b.outputs[0], d.inputs["Normal"])
    nt.links.new(d.outputs[0], o.inputs[0])
    return m


def _steel():
    m = bpy.data.materials.get("Rusty steel") or bpy.data.materials.new("Rusty steel")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o, d, n, r, b = (nt.nodes.new(k) for k in ("ShaderNodeOutputMaterial", "ShaderNodeBsdfPrincipled", "ShaderNodeTexNoise", "ShaderNodeValToRGB", "ShaderNodeBump"))
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 2.6, 12
    r.color_ramp.elements[0].color, r.color_ramp.elements[0].position = (0.10, 0.09, 0.085, 1), 0.42
    r.color_ramp.elements[1].color, r.color_ramp.elements[1].position = (0.26, 0.085, 0.03, 1), 0.6
    d.inputs["Metallic"].default_value, d.inputs["Roughness"].default_value = 0.8, 0.45
    b.inputs["Strength"].default_value = 0.25
    nt.links.new(n.outputs[0], r.inputs[0])
    nt.links.new(r.outputs[0], d.inputs["Base Color"])
    nt.links.new(n.outputs[0], b.inputs["Height"])
    nt.links.new(b.outputs[0], d.inputs["Normal"])
    nt.links.new(d.outputs[0], o.inputs[0])
    return m


def _dust_material(tone):
    m = bpy.data.materials.new("Dust")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    o, x, t, d, c, g, r, n, mu, i, mu2 = (nt.nodes.new(k) for k in ("ShaderNodeOutputMaterial", "ShaderNodeMixShader", "ShaderNodeBsdfTransparent", "ShaderNodeEmission", "ShaderNodeTexCoord", "ShaderNodeTexGradient",
                                                                "ShaderNodeMapRange", "ShaderNodeTexNoise", "ShaderNodeMath", "ShaderNodeObjectInfo", "ShaderNodeMath"))
    g.gradient_type = "SPHERICAL"
    r.inputs["From Max"].default_value, r.interpolation_type = 0.8, "SMOOTHSTEP"
    n.noise_dimensions = "4D"
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 1.7, 6
    mu.operation = mu2.operation = "MULTIPLY"
    d.inputs[0].default_value = (*[min(1.0, 1.25 * v + 0.04) for v in tone], 1)
    nt.links.new(c.outputs["Object"], g.inputs[0])
    nt.links.new(c.outputs["Object"], n.inputs["Vector"])
    nt.links.new(i.outputs["Random"], n.inputs["W"])
    nt.links.new(g.outputs["Fac"], r.inputs["Value"])
    nt.links.new(r.outputs[0], mu.inputs[0])
    nt.links.new(n.outputs[0], mu.inputs[1])
    nt.links.new(mu.outputs[0], mu2.inputs[0])
    nt.links.new(i.outputs["Alpha"], mu2.inputs[1])
    nt.links.new(mu2.outputs[0], x.inputs[0])
    nt.links.new(t.outputs[0], x.inputs[1])
    nt.links.new(d.outputs[0], x.inputs[2])
    nt.links.new(x.outputs[0], o.inputs[0])
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = "BLENDED"
    return m


def _shown_from(ob, first, frame):
    ob.hide_render = ob.hide_viewport = True
    for p in ("hide_render", "hide_viewport"):
        ob.keyframe_insert(p, frame=first)
    ob.hide_render = ob.hide_viewport = False
    for p in ("hide_render", "hide_viewport"):
        ob.keyframe_insert(p, frame=frame)


def _tone(man, scene, spot):
    """The usual color of the ground there, linear."""
    best = None
    for o in model.objects(scene):
        if o.get("vfxts_kind") in model.GROUND and "Color" in o.data.color_attributes:
            n = len(o.data.vertices)
            co = np.empty(n * 3, np.float32)
            o.data.vertices.foreach_get("co", co)
            d = np.linalg.norm(co.reshape(-1, 3) + np.array(o.location) - spot, axis=1)
            k = np.argsort(d)[:200]
            if best is None or d[k[0]] < best[0]:
                col = np.empty(n * 4, np.float32)
                o.data.color_attributes["Color"].data.foreach_get("color", col)
                best = d[k[0]], np.median(col.reshape(-1, 4)[k, :3], axis=0)
    return tuple(float(v) for v in best[1]) if best else (0.22, 0.21, 0.2)


def make(context, man, spot, normal, radius, how="BALL", thing=None, seed=0):
    """Prepare a break at a place, at the current frame. physics.bake lets it happen. how: BALL, THING or FALL."""
    scene, frame = context.scene, context.scene.frame_current
    frame = max(frame, scene.frame_start + 1)
    clip = importer.find(bpy.data.movieclips, man, "plate")
    cam = importer.find(bpy.data.objects, man, "camera")
    rng = np.random.default_rng(seed + frame)
    ident = "%d-%d" % (frame, rng.integers(1e6))
    top = importer.collection(scene, man, "root", "VFX %s" % man["project"]["name"])
    coll = importer.collection(scene, man, "break:" + ident, "Broken ground, frame %d" % frame, top)
    n = Vector(normal).normalized()
    turn = Vector((0, 0, 1)).rotation_difference(n).to_matrix().to_4x4()
    base = Matrix.Translation(Vector(spot)) @ turn
    tone = _tone(man, scene, np.array(spot))
    im, _, offset = _still(man, clip, frame)
    ground, earth = _ground_material(man, "Ground, frame %d" % frame, im, offset, tone), _earth(man, tone)
    # Small pieces in the middle, large ones outside, with an uneven outer edge.
    count = 46
    r = radius * np.sqrt(rng.random(count)) ** 1.5 * 0.97
    a = np.arange(count) * 2.39996 + rng.random(count) * 0.8
    seeds = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    edge = np.linspace(0, 2 * np.pi, 22, endpoint=False)
    border = np.stack([np.cos(edge), np.sin(edge)], 1) * radius
    thick = 0.13 * radius
    now = scene.frame_current
    scene.frame_set(frame)
    context.view_layer.update()

    def put(name, verts, faces, mats, which, role):
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], faces)
        for m in mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", np.array(which, np.int32))
        ob = importer.tag(bpy.data.objects.new(name, me), man, "break-part:%s:%s" % (ident, role))
        ob[KEY] = role
        ob["vfxts_break_frame"] = frame
        ob["vfxts_break_id"] = ident
        coll.objects.link(ob)
        return ob

    def picture(ob):
        """Every corner of a top face gets its place in the footage."""
        uv = ob.data.uv_layers.new(name="Footage")
        for p in ob.data.polygons:
            if p.material_index == 0:
                for i in p.loop_indices:
                    q = world_to_camera_view(scene, cam, ob.matrix_world @ ob.data.vertices[ob.data.loops[i].vertex_index].co)
                    uv.data[i].uv = (q.x, q.y)

    made = []
    for k, poly in enumerate(cells(seeds, border)):
        c = poly.mean(0)
        t = thick * (0.7 + 0.6 * rng.random())
        m = len(poly)
        if sum(float(x[0] * y[1] - x[1] * y[0]) for x, y in zip(poly - c, np.roll(poly - c, -1, 0))) < 0:
            poly = poly[::-1]
        low = c + (poly - c) * 0.82
        verts = [(0, 0, 0), *[(*(p - c), 0) for p in poly], *[(*(p - c), -t * (0.8 + 0.4 * rng.random())) for p in low]]
        faces = [(0, 1 + i, 1 + (i + 1) % m) for i in range(m)] + [(1 + i, 1 + m + i, 1 + m + (i + 1) % m, 1 + (i + 1) % m) for i in range(m)] + [tuple(range(2 * m, m, -1))]
        # The origin in the middle of the weight.
        verts = [(x, y, z + t / 2) for x, y, z in verts]
        ob = put("Piece %d" % (k + 1), verts, faces, [ground, earth], [0] * m + [1] * (m + 1), "piece")
        ob.matrix_world = base @ Matrix.Translation((c[0], c[1], -t / 2))
        context.view_layer.update()
        picture(ob)
        _shown_from(ob, scene.frame_start, frame)
        made.append(ob)
    # The pit: a bowl under the pieces.
    deep = (0.55 if how != "FALL" else 2.6) * radius
    rings, seg, verts, faces = 7, 22, [], []
    for i in range(rings):
        f = i / (rings - 1)
        for e in edge:
            q = radius * (1 - f) ** (0.6 if how != "FALL" else 0.12) if i < rings - 1 else 0.02 * radius
            jag = 1 + (0.10 * rng.random() if 0 < i < rings - 1 else 0.0)
            verts.append((q * jag * math.cos(e), q * jag * math.sin(e), -deep * f ** (0.8 if how != "FALL" else 1.0)))
    for i in range(rings - 1):
        for j in range(seg):
            faces.append((i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j))
    faces.append(tuple((rings - 1) * seg + j for j in range(seg)))
    pit = put("Pit", verts, faces, [earth], [0] * len(faces), "pit")
    pit.matrix_world = base
    _shown_from(pit, scene.frame_start, frame)
    pit["vfxts_radius"] = radius
    # The real ground must not hide the pit any more.
    for o in model.objects(scene):
        if o.get("vfxts_kind") not in model.GROUND:
            continue
        nv = len(o.data.vertices)
        co = np.empty(nv * 3, np.float32)
        o.data.vertices.foreach_get("co", co)
        q = (co.reshape(-1, 3) + np.array(o.location) - np.array(spot)) @ np.array(turn.to_3x3())
        hit = np.flatnonzero((np.linalg.norm(q[:, :2], axis=1) < radius * 1.0) & (np.abs(q[:, 2]) < 0.4 * radius))
        if not len(hit):
            continue
        name = "Hole " + ident
        g = o.vertex_groups.new(name=name)
        g.add(hit.tolist(), 1.0, "REPLACE")
        mod = o.modifiers.new(name, "MASK")
        mod.vertex_group, mod.invert_vertex_group = name, True
        for p in ("show_render", "show_viewport"):
            setattr(mod, p, False)
            mod.keyframe_insert(p, frame=scene.frame_start)
            setattr(mod, p, True)
            mod.keyframe_insert(p, frame=frame)
    # What hits the ground.
    if how in ("BALL", "THING"):
        if how == "THING" and thing is not None:
            ball = thing
            c = importer._corners(ball)
            size = float((c.max(0) - c.min(0)).max()) / 2
            rest = ball.matrix_world.copy()
            rest.translation = Vector(spot) + n * float(rest.translation.z - c[:, 2].min())
            ball[KEY], ball["vfxts_break_frame"], ball["vfxts_break_id"] = "ball", frame, ident
        else:
            size = 0.3 * radius
            bpy.ops.mesh.primitive_uv_sphere_add(radius=size, segments=48, ring_count=24, location=(0, 0, 0))
            ball = context.active_object
            ball.name = "Steel ball"
            for u in list(ball.users_collection):
                u.objects.unlink(ball)
            coll.objects.link(ball)
            importer.tag(ball, man, "break-part:%s:ball" % ident)
            ball[KEY], ball["vfxts_break_frame"], ball["vfxts_break_id"] = "ball", frame, ident
            ball.data.materials.append(_steel())
            for p in ball.data.polygons:
                p.use_smooth = True
            rest = Matrix.Translation(Vector(spot) + n * size)
        step = 0.42 * radius  # per frame; what it has when it hits, physics goes on with
        way = 14
        for i in range(way + 1):
            f = frame - way + i
            if f < scene.frame_start:
                continue
            ball.location = rest.translation + n * step * (way - i) + Vector((0.12, 0.05, 0)) * step * (way - i)
            ball.keyframe_insert("location", frame=f)
        if how == "BALL":
            _shown_from(ball, scene.frame_start, max(scene.frame_start + 1, frame - way))
    # Dust.
    dust = _dust_material(tone)
    fps = scene.render.fps / scene.render.fps_base
    for k in range(16 if how != "FALL" else 9):
        e, q = rng.random() * 6.283, radius * (0.25 + 0.85 * rng.random())
        me = bpy.data.meshes.new("Dust")
        me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)])
        me.materials.append(dust)
        ob = put_dust(me, man, ident, coll, k)
        con = ob.constraints.new("COPY_ROTATION")
        con.target = cam
        start = base @ Vector((0.5 * q * math.cos(e), 0.5 * q * math.sin(e), 0.05 * radius))
        end = base @ Vector((1.6 * q * math.cos(e), 1.6 * q * math.sin(e), radius * (0.35 + 0.8 * rng.random())))
        life = int(fps * (1.3 + 1.4 * rng.random()))
        strong = 0.55 + 0.35 * rng.random()
        for t in np.linspace(0, 1, 9):
            f = frame + t * life
            ease = 1 - (1 - t) ** 3
            ob.location = start.lerp(end, ease)
            s = radius * (0.12 + (0.55 + 0.5 * ((k * 7) % 5) / 5) * ease)
            ob.scale = (s, s, s)
            ob.color = (1, 1, 1, strong * min(1, t * 9) * (1 - t) ** 1.3)
            ob.keyframe_insert("location", frame=f)
            ob.keyframe_insert("scale", frame=f)
            ob.keyframe_insert("color", frame=f)
        _shown_from(ob, scene.frame_start, frame)
    scene.cycles.transparent_max_bounces = max(scene.cycles.transparent_max_bounces, 32)
    scene.frame_set(now)
    return ident


def put_dust(me, man, ident, coll, k):
    ob = importer.tag(bpy.data.objects.new("Dust", me), man, "break-part:%s:dust%d" % (ident, k))
    ob[KEY], ob["vfxts_break_id"] = "dust", ident
    ob.visible_shadow = False
    coll.objects.link(ob)
    return ob


def remove(scene, ident):
    for o in objects(scene):
        if o["vfxts_break_id"] == ident:
            if importer.TAG in o:
                bpy.data.objects.remove(o)
            else:  # the user's own thing stays
                o.animation_data_clear()
                for k in (KEY, "vfxts_break_id", "vfxts_break_frame"):
                    o.pop(k, None)
    for o in model.objects(scene):
        for m in [m for m in o.modifiers if m.name == "Hole " + ident]:
            o.modifiers.remove(m)
        g = o.vertex_groups.get("Hole " + ident)
        if g:
            o.vertex_groups.remove(g)
    for c in [c for c in bpy.data.collections if str(c.get(importer.TAG, "")).endswith(":break:" + ident)]:
        bpy.data.collections.remove(c)


def _cut(poly, n, d):
    """The part of a convex polygon where n . p <= d."""
    side = [float(p @ n) - d for p in poly]
    out = []
    for a, b, x, y in zip(poly, poly[1:] + poly[:1], side, side[1:] + side[:1]):
        if x <= 0:
            out.append(a)
        if x * y < 0:
            out.append(a + (b - a) * x / (x - y))
    return out


def around(mids, far):
    """The ground around pits as simple solids, because things stand still only on those. mids are (center, radius) in the plane of the ground.

    Gives (corners, plain): plain rectangles everywhere, and small pieces only next to a pit. Long thin pieces would make things on them jump.
    """
    lines = [sorted({-far, far, *[float(c[k] + s * 1.25 * r) for c, r in mids for s in (-1, 1)]}) for k in (0, 1)]
    out = []
    for x0, x1 in zip(lines[0], lines[0][1:]):
        for y0, y1 in zip(lines[1], lines[1][1:]):
            cell = [np.array(p, float) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
            m = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            if not any(np.abs(m - c).max() < 1.25 * r for c, r in mids):
                out.append((cell, True))
                continue
            for i, (c, r) in enumerate(mids):
                mine = cell
                for k, (o, _) in enumerate(mids):
                    if k != i:
                        n = o - c
                        mine = _cut(mine, n, float((o + c) / 2 @ n))
                edge = np.linspace(0, 2 * np.pi, 23)
                for a, b in zip(edge[:-1], edge[1:]):
                    p, q = c + r * np.array([np.cos(a), np.sin(a)]), c + r * np.array([np.cos(b), np.sin(b)])
                    left, right = np.array([np.sin(a), -np.cos(a)]), np.array([-np.sin(b), np.cos(b)])
                    inner = -(p + q - 2 * c)
                    piece = _cut(_cut(_cut(mine, left, float(left @ c)), right, float(right @ c)), inner, float(inner @ p))
                    if len(piece) >= 3:
                        out.append((piece, False))
    return out


def bodies(scene, body):
    """Rigid bodies for everything that breaks. body is physics._body."""
    for o in objects(scene):
        role = o[KEY]
        if role == "dust":
            continue
        f = o["vfxts_break_frame"]
        if role == "pit":
            body(o, "PASSIVE", "MESH", friction=0.9)
            continue
        vol = 1.0
        c = importer._corners(o)
        vol = float(np.prod(np.maximum(c.max(0) - c.min(0), 1e-3)))
        r = body(o, "ACTIVE", "CONVEX_HULL", moving=True, mass=vol * (2300 if role == "piece" else 9000) * 0.6, friction=0.8)
        r.restitution = 0.12
        r.kinematic = True
        o.keyframe_insert("rigid_body.kinematic", frame=scene.frame_start)
        o.keyframe_insert("rigid_body.kinematic", frame=f)
        r.kinematic = False
        o.keyframe_insert("rigid_body.kinematic", frame=f + 1)
