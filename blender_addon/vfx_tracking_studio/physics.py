# SPDX-License-Identifier: GPL-3.0-or-later
"""Real things and your own objects in one world: yours fall, stand, ride along and are knocked over; the filmed ones move as filmed.

Blender's rigid bodies do the movement. Jelly is a rigid body too, with a wobble on top that is calculated from how it is shaken, and
that keeps its foot where it stands. So it cannot sink into things or explode, and it can push others and be pushed.
"""

import contextlib

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import compat, importer, model, moves, people, rubble

KINDS = [("SOLID", "Solid", "Falls, stands and can be knocked over"), ("JELLY", "Jelly", "Like solid, and it wobbles"),
         ("FIXED", "Fixed", "Never moves, but others bump into it"), ("NONE", "No physics", "Others pass through it")]
WEIGHT = [("FOAM", "Very light", "Like foam or cardboard", 60), ("WOOD", "Light", "Like wood or plastic", 500), ("WATER", "Medium", "Like water, jelly or a person", 1000),
          ("STONE", "Heavy", "Like stone", 2500), ("METAL", "Very heavy", "Like steel", 7800)]
DENSITY = {k: d for k, _, _, d in WEIGHT}
KEYS = ("Lean X", "Lean Y", "Squash", "Foot")


def own(scene):
    """The user's meshes, without helpers of this add-on."""
    return [o for o in scene.objects if o.type == "MESH" and importer.TAG not in o and not o.get("vfxts_core") and rubble.KEY not in o and not o.is_shadow_catcher and not o.is_holdout and o.visible_get()]


def _size(ob):
    c = importer._corners(ob)
    return c.min(0), c.max(0)


def _ground(scene, man, spots):
    """A smooth, level or slightly sloped floor for physics where the scene has nearly flat ground. None when the ground is uneven there."""
    dg = bpy.context.evaluated_depsgraph_get()
    p = []
    flat = [o for o in model.objects(scene) if o.get("vfxts_kind") in model.GROUND]
    if not flat:
        return ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]) if importer.has_floor(man) else None
    big = max(max(b[0] - a[0], b[1] - a[1]) for a, b in spots)
    for lo, hi in spots:
        mid, r = (lo + hi) / 2, max(hi[0] - lo[0], hi[1] - lo[1]) * 1.5
        for x in np.linspace(-r, r, 7):
            for y in np.linspace(-r, r, 7):
                best = None
                for o in flat:
                    inv = o.matrix_world.inverted()
                    ok, at, n, _ = o.evaluated_get(dg).ray_cast(inv @ Vector((mid[0] + x, mid[1] + y, hi[2] + 50 * big)), inv.to_3x3() @ Vector((0, 0, -1)))
                    if ok:
                        at = o.matrix_world @ at
                        best = at if best is None or at.z > best.z else best
                if best is not None:
                    p.append(tuple(best))
    if len(p) < 12:
        return ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]) if importer.has_floor(man) else None
    p = np.array(p)
    if importer.has_floor(man) and np.median(np.abs(p[:, 2])) < 0.08 * big + 0.02:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]
    w = np.ones(len(p))
    for _ in range(8):
        c = (w[:, None] * p).sum(0) / w.sum()
        _, _, v = np.linalg.svd((p - c) * np.sqrt(w)[:, None], full_matrices=False)
        off = (p - c) @ v[2]
        w = 1 / (1 + (off / (np.median(np.abs(off)) * 2 + 1e-6)) ** 2)
    if np.median(np.abs(off)) > 0.06 * big:
        return None
    n = v[2] if v[2][2] > 0 else -v[2]
    return c.tolist(), n.tolist()


@contextlib.contextmanager
def _visible(ob):
    """Blender's physics commands refuse hidden objects, and filmed things are hidden in the fast view. So they are shown for a moment."""
    was = ob.hide_get(), ob.hide_viewport
    ob.hide_viewport = False
    ob.hide_set(False)
    try:
        with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob], selected_editable_objects=[ob]):
            yield
    finally:
        ob.hide_set(was[0])
        ob.hide_viewport = was[1]


def _body(ob, kind, shape, moving=False, mass=1.0, friction=0.8, margin=0.0):
    if ob.rigid_body is None:
        with _visible(ob):
            bpy.ops.rigidbody.object_add(type=kind)
    r = ob.rigid_body
    r.type, r.collision_shape = kind, shape
    r.mesh_source = "BASE" if ob.data.shape_keys is None and not ob.modifiers else "DEFORM"
    # Blender multiplies the bounce of both. So real things have all of it, and each object of the user says how much it bounces.
    r.kinematic, r.mass, r.friction, r.restitution = moving, max(mass, 1e-3), friction, 1.0 if kind == "PASSIVE" else 0.05
    r.use_margin, r.collision_margin = True, margin
    r.linear_damping, r.angular_damping = 0.02, 0.08
    return r


def _hull(p):
    """Convex hull of points: a bmesh, its volume and the middle of its volume."""
    import bmesh
    if len(p) > 3000:
        p = p[np.random.default_rng(0).permutation(len(p))[:3000]]
    bm = bmesh.new()
    for q in p:
        bm.verts.new(q)
    bmesh.ops.convex_hull(bm, input=bm.verts)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bmesh.ops.triangulate(bm, faces=bm.faces)
    a, b, c = (np.array([f.verts[k].co for f in bm.faces]).reshape(-1, 3) for k in range(3))
    inner = p.mean(0)
    vol = np.abs(np.einsum("ij,ij->i", a - inner, np.cross(b - inner, c - inner))) / 6 if len(a) else np.zeros(1)
    mid = ((a + b + c + inner) / 4 * vol[:, None]).sum(0) / vol.sum() if vol.sum() > 1e-15 else inner
    return bm, float(vol.sum()), mid


def _parts(n, edges):
    """Number of the loose part every vertex belongs to."""
    at = np.arange(n)
    while len(edges):
        a, b = at[edges[:, 0]], at[edges[:, 1]]
        low = np.minimum(a, b)
        new = at.copy()
        np.minimum.at(new, a, low)
        np.minimum.at(new, b, low)
        new = new[new]
        if (new == at).all():
            break
        at = new
    return np.unique(at, return_inverse=True)[1]


def _core(ob, soft):
    """The body that physics moves in place of an object, with the origin in the middle of its weight, where Blender looks for it.

    It is the hull of the object, or one hull for every loose part when these leave much room between them, as in a lamp. The object
    follows it and stays as the user made it. A jelly gets a flat foot, so that a round one does not roll away.
    Returns the body and its collision shape.
    """
    e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    data = e.to_mesh()
    m = np.array(ob.matrix_world)
    p = np.empty(len(data.vertices) * 3, np.float32)
    data.vertices.foreach_get("co", p)
    edges = np.empty(len(data.edges) * 2, np.int32)
    data.edges.foreach_get("vertices", edges)
    e.to_mesh_clear()
    p = p.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    if soft:
        p[:, 2] = np.maximum(p[:, 2], p[:, 2].min() + SAG * np.ptp(p[:, 2]))
    whole = _hull(p)
    made, shape = [whole], "CONVEX_HULL"
    if not soft and len(edges):
        of = _parts(len(p), edges.reshape(-1, 2))
        big = [k for k in range(of.max() + 1) if (of == k).sum() >= 4] if of.max() < 200 else []
        if 1 < len(big) <= 24:
            some = [_hull(p[of == k]) for k in big]
            if sum(h[1] for h in some) < 0.6 * whole[1]:
                whole[0].free()
                made, shape = some, "COMPOUND"
            else:
                for h in some:
                    h[0].free()
    volume = max(sum(h[1] for h in made), 1e-9)
    # Shades and seats are mostly hollow and feet are heavy, or a lamp would not stand. So a part counts up to four times as much at the foot as at the top.
    low, tall = float(p[:, 2].min()), max(float(np.ptp(p[:, 2])), 1e-9)
    weigh = [h[1] * (1 + 3 * (1 - (h[2][2] - low) / tall) ** 2) + 1e-12 for h in made]
    mid = sum(w * h[2] for w, h in zip(weigh, made)) / sum(weigh)
    _drop_core(ob.name)
    coll = ob.users_collection[0]

    def solid(name, which):
        verts, faces = [], []
        for bm, _, _ in which:
            n = len(verts)
            bm.verts.index_update()
            verts += [tuple(np.array(v.co) - mid) for v in bm.verts]
            faces += [tuple(n + v.index for v in f.verts) for f in bm.faces]
        me = bpy.data.meshes.new(name)
        me.from_pydata(verts, [], faces)
        o = bpy.data.objects.new(name, me)
        o["vfxts_core"] = ob.name
        coll.objects.link(o)
        o.hide_render, o.display_type = True, "BOUNDS"
        return o

    core = solid(ob.name + " core", made)
    core.matrix_world = Matrix.Translation(Vector(mid))
    core["vfxts_volume"] = volume
    bpy.context.view_layer.update()
    if shape == "COMPOUND":  # one simple solid for every part, which hold together as one body
        for k, h in enumerate(made):
            o = solid("%s part %d" % (ob.name, k + 1), [h])
            o["vfxts_part"] = True
            o.parent = core
        bpy.context.view_layer.update()
        for o in core.children:
            _body(o, "ACTIVE", "CONVEX_HULL", mass=0.1, margin=0.0)
    for bm, _, _ in made:
        bm.free()
    return core, shape


def _drop_core(name):
    for o in [o for o in bpy.data.objects if o.get("vfxts_core") == name]:
        me = o.data
        bpy.data.objects.remove(o)
        if me.users == 0:
            bpy.data.meshes.remove(me)


SAG = 0.1  # how much of its height a jelly gives way where it stands


def _start(ob):
    """An object keeps where the user put it, however often physics is calculated."""
    if ob.animation_data and ob.animation_data.action:
        return
    ob["vfxts_start"] = [x for r in ob.matrix_world for x in r]


def clear(scene, forget=True):
    """Take the physics away again. Objects go back to where they were put."""
    w = scene.rigidbody_world
    if w and w.point_cache.is_baked:
        with bpy.context.temp_override(scene=scene, point_cache=w.point_cache):
            bpy.ops.ptcache.free_bake()
    for name in {o["vfxts_core"] for o in scene.objects if o.get("vfxts_core")}:
        mine = bpy.data.objects.get(name)
        if mine:
            con = mine.constraints.get("VFX physics")
            if con:
                mine.constraints.remove(con)
            _drop_keys(mine)
            if "vfxts_start" in mine:
                mine.matrix_world = Matrix(np.array(mine["vfxts_start"]).reshape(4, 4).tolist())
        _drop_core(name)
    for o in list(scene.objects):
        if o.rigid_body is not None and (o.get("vfxts_body") or importer.TAG in o or rubble.KEY in o):
            with _visible(o):
                bpy.ops.rigidbody.object_remove()
            o.pop("vfxts_body", None)
            if rubble.KEY in o:
                _forget_keys(o)
    for o in [o for o in scene.objects if ":physics-ground" in str(o.get(importer.TAG, ""))]:
        bpy.data.objects.remove(o)
    if forget:
        scene.frame_set(scene.frame_start)


def _forget_keys(ob):
    """Keyframes of a body that is gone."""
    if ob.animation_data and ob.animation_data.action:
        f = compat._fcurves(ob, ob.animation_data.action)
        for c in [c for c in f if c.data_path.startswith("rigid_body")]:
            f.remove(c)


def _drop_keys(ob):
    k = ob.data.shape_keys
    if not k:
        return
    if k.animation_data and k.animation_data.action:
        a = k.animation_data.action
        k.animation_data_clear()
        if a.users == 0:
            bpy.data.actions.remove(a)
    for n in KEYS:
        b = k.key_blocks.get(n)
        if b:
            ob.shape_key_remove(b)
    if len(k.key_blocks) == 1:
        ob.shape_key_remove(k.key_blocks[0])


def setup(context, man):
    """Bodies for everything that takes part. Returns the objects, and pairs of objects and the bodies they follow."""
    scene = context.scene
    clear(scene, forget=False)
    context.view_layer.update()
    mine = [o for o in own(scene) if o.vfxts_physics.kind != "NONE"]
    real = moves.objects(scene)
    broken = rubble.objects(scene)
    if not mine and not broken:
        return [], []
    if scene.rigidbody_world is None:
        with context.temp_override(scene=scene):
            bpy.ops.rigidbody.world_add()
    w = scene.rigidbody_world
    w.enabled = True
    if w.collection is None:
        w.collection = bpy.data.collections.new("RigidBodyWorld")
    fps = scene.render.fps / scene.render.fps_base
    w.substeps_per_frame = int(np.clip(round(600 / fps), 10, 60))
    w.solver_iterations = 30
    w.time_scale = 1.0
    w.point_cache.frame_start, w.point_cache.frame_end = scene.frame_start, scene.frame_end
    spots, bodies = [], []
    for o in mine:
        _start(o)
        lo, hi = _size(o)
        spots.append((lo, hi))
        size = float((hi - lo).max())
        s = o.vfxts_physics
        fixed = s.kind == "FIXED" or bool(o.animation_data and o.animation_data.action)  # what the user animates pushes, but is not pushed
        body = o
        if not fixed:
            body, shape = _core(o, s.kind == "JELLY")
            bodies.append((o, body))
        mass = 1.0 if fixed else max(body["vfxts_volume"], 1e-6) * DENSITY[s.weight]
        r = _body(body, "PASSIVE" if fixed else "ACTIVE", shape if not fixed else "MESH", moving=fixed and s.kind != "FIXED", mass=mass, friction=1.0 if s.kind == "JELLY" else 0.7,
                  margin=0.002 * size)
        if s.kind == "JELLY":
            r.angular_damping, r.linear_damping = 0.6, 0.05
        if not fixed:
            r.use_deactivation = True
            r.use_start_deactivated = s.wait
            r.restitution = s.bounce
        body["vfxts_body"] = True
    for o in real:
        lo, hi = _size(o)
        _body(o, "PASSIVE", "CONVEX_HULL", moving=True, friction=1.0, margin=0.001 * float((hi - lo).max()))
    solid = {x.layer_id for x in scene.vfxts.layers if x.collide}
    for o in people.objects(scene):
        if o.get("vfxts_layer") in solid:
            _body(o, "PASSIVE", "BOX", moving=True, friction=0.6)
    pits = [o for o in broken if o[rubble.KEY] == "pit"]
    for p in pits:
        r = p["vfxts_radius"]
        c = np.array(p.matrix_world.translation)
        spots.append((c - r, c + np.array([r, r, 0.2 * r])))
    g = _ground(scene, man, spots)
    if g is None and pits:
        g = tuple(pits[0].matrix_world.translation), tuple(pits[0].matrix_world.to_3x3() @ Vector((0, 0, 1)))
    if g:
        me = bpy.data.meshes.new("Ground for physics")
        far = 60 * max(float((b - a).max()) for a, b in spots)
        thick = 0.01 * far  # half of it; the body is centered on its origin
        me.from_pydata([(x, y, z) for z in (-thick, thick) for x, y in ((-far, -far), (far, -far), (far, far), (-far, far))], [],
                       [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
        coll = importer.collection(scene, man, "root", "VFX %s" % man["project"]["name"])
        ob = importer._object(man, "physics-ground", "Ground for physics", me, coll)
        at, n = Vector(g[0]), Vector(g[1]).normalized()
        mid = np.mean([(a + b) / 2 for a, b in spots], 0)
        at = Vector((mid[0], mid[1], at.z - (n.x * (mid[0] - at.x) + n.y * (mid[1] - at.y)) / n.z))
        if pits:
            at = Vector(pits[0].matrix_world.translation)  # exactly where it breaks
            place = Matrix.LocRotScale(at, Vector((0, 0, 1)).rotation_difference(n), None)
            inv = place.inverted()
            mids = [(np.array((inv @ p.matrix_world.translation)[:2]), p["vfxts_radius"]) for p in pits]
            low = 4 * max(r for _, r in mids)
            for k, (poly, plain) in enumerate(rubble.around(mids, far)):
                c = np.mean(poly, 0)
                part = bpy.data.meshes.new("Ground for physics")
                m = len(poly)
                part.from_pydata([(*(q - c), z) for z in (-low / 2, low / 2) for q in poly], [],
                                 [tuple(range(m - 1, -1, -1)), tuple(range(m, 2 * m)), *[(i, (i + 1) % m, m + (i + 1) % m, m + i) for i in range(m)]])
                o = importer._object(man, "physics-ground-part:%d" % k, "Ground for physics %d" % (k + 1), part, coll)
                o.matrix_world = place @ Matrix.Translation((c[0], c[1], -low / 2))
                o.hide_render, o.display_type = True, "BOUNDS"
                o.hide_set(True)
                _body(o, "PASSIVE", "BOX" if plain else "CONVEX_HULL", friction=1.0)
            bpy.data.objects.remove(ob)
            ob = None
        else:
            ob.matrix_world = Matrix.LocRotScale(at - n * thick, Vector((0, 0, 1)).rotation_difference(n), None)
        if ob:
            ob.hide_render = True
            ob.display_type = "BOUNDS"
            ob.hide_set(True)
            _body(ob, "PASSIVE", "BOX", friction=1.0)
    if broken:
        rubble.bodies(scene, _body)
    lo, hi = np.min([a for a, _ in spots], 0), np.max([b for _, b in spots], 0)
    reach = 12 * max(float((b - a).max()) for a, b in spots)
    for o in model.objects(scene):  # walls, furniture and roofs around the action
        if g and o.get("vfxts_kind") in model.GROUND:
            continue
        a, b = _size(o)
        if (a < hi + reach).all() and (b > lo - reach).all():
            _body(o, "PASSIVE", "MESH", friction=0.9)
    return mine, bodies


def bake(context, man, progress=lambda f: None):
    """Calculate everything and keep the result. Returns what is worth telling the user."""
    scene = context.scene
    now = scene.frame_current
    mine, bodies = setup(context, man)
    if not mine and not rubble.objects(scene):
        return None
    for ob, core in bodies:
        con = ob.constraints.new("CHILD_OF")
        con.name = "VFX physics"
        con.target = core
        con.inverse_matrix = core.matrix_world.inverted()
    scene.frame_set(scene.frame_start)
    w = scene.rigidbody_world
    with context.temp_override(scene=scene, point_cache=w.point_cache):
        bpy.ops.ptcache.bake(bake=True)
    jellies = [(o, c) for o, c in bodies if o.vfxts_physics.kind == "JELLY"]
    if jellies:
        frames = np.arange(scene.frame_start, scene.frame_end + 1)
        way = {core.name: np.empty((len(frames), 4, 4)) for _, core in jellies}
        for i, f in enumerate(frames):
            scene.frame_set(int(f))
            dg = context.evaluated_depsgraph_get()
            for _, core in jellies:
                way[core.name][i] = np.array(core.evaluated_get(dg).matrix_world)
            progress(i / len(frames))
        for ob, core in jellies:
            wobble(ob, way[core.name], frames, scene.render.fps / scene.render.fps_base, ob.vfxts_physics.wobble)
    scene.frame_set(now)
    return {"objects": len(mine), "jellies": len(jellies), "real": len(moves.objects(scene))}


def wobble(ob, way, frames, fps, soft):
    """Bend and squash a jelly the way its foot is shaken. A few shapes are mixed over time, so the result renders everywhere."""
    _drop_keys(ob)
    co = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", co)
    m0 = np.array(ob["vfxts_start"]).reshape(4, 4) if "vfxts_start" in ob else np.array(ob.matrix_world)
    p = co.reshape(-1, 3).astype(float) @ m0[:3, :3].T
    inv = np.linalg.inv(m0[:3, :3])
    lo, hi = p.min(0), p.max(0)
    h, mid = float(hi[2] - lo[2]) or 1.0, (lo + hi) / 2
    t = (p[:, 2] - lo[2]) / h
    if ob.data.shape_keys is None:
        ob.shape_key_add(name="Basis", from_mix=False)
    q = {k: p.copy() for k in KEYS}
    bend = np.clip((t - SAG) / (1 - SAG), 0, 1) ** 1.4
    q["Lean X"][:, 0] += bend * h
    q["Lean Y"][:, 1] += bend * h
    low = lo[2] + SAG * h
    q["Squash"][:, 2] = np.where(p[:, 2] > low, low + (p[:, 2] - low) * 0.5, p[:, 2])
    wide = 1 + 0.42 * np.sin(np.pi * np.clip(0.12 + 0.76 * t, 0, 1))
    q["Squash"][:, :2] = mid[:2] + (p[:, :2] - mid[:2]) * wide[:, None]
    q["Foot"][:, 2] = np.maximum(p[:, 2], low)  # pressed flat by its own weight, a little wider above
    wide = 1 + 0.10 * np.exp(-(((t - 0.2) / 0.16) ** 2))
    q["Foot"][:, :2] = mid[:2] + (p[:, :2] - mid[:2]) * wide[:, None]
    for name, v in q.items():
        k = ob.shape_key_add(name=name, from_mix=False)
        k.slider_min, k.slider_max = -3, 3
        k.data.foreach_set("co", (v @ inv.T).astype(np.float32).ravel())
    # A weight on a spring, shaken by its foot, in the space of the jelly.
    turn = way[:, :3, :3] @ np.linalg.inv(way[0, :3, :3])
    v = np.gradient(way[:, :3, 3], axis=0) * fps
    a = np.gradient(v, axis=0) * fps
    g = np.array([0, 0, -9.81])
    falls = np.linalg.norm(a - g, axis=1) < 4.0  # nothing presses on it
    falls &= np.r_[falls[1:], falls[-1]]  # its foot is flat when it touches
    steps, rate = 24, 3.4 - 2.0 * soft
    k = (2 * np.pi * rate) ** 2 * np.array([1.0, 1.0, 2.0])
    c = 2 * (0.13 - 0.05 * soft) * np.sqrt(k)
    x, u, out, dt = np.zeros(3), np.zeros(3), np.zeros((len(frames), 3)), 1 / fps / steps
    for i in range(len(frames)):
        feels = np.zeros(3) if falls[i] else turn[i].T @ (g - a[i])
        push = np.clip(feels, -80, 80) / h * (0.45 + 0.75 * soft)
        for _ in range(steps):
            u += (push - k * x - c * u) * dt
            x = x + u * dt
        out[i] = LIMIT * np.tanh(x / LIMIT)
    foot = np.convolve(np.r_[1.0 - falls[0], 1.0 - falls, 1.0 - falls[-1]], [0.25, 0.5, 0.25], "valid")
    foot = np.maximum(foot, 1.0 - falls)
    for name, val in zip(KEYS, (out[:, 0], out[:, 1], -2 * out[:, 2], foot)):
        compat.set_curves(ob.data.shape_keys, ob.name + " wobble", 'key_blocks["%s"].value' % name, frames, val)
    ob.data.update()


LIMIT = np.array([0.5, 0.5, 0.35])
