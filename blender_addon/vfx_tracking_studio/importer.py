# SPDX-License-Identifier: GPL-3.0-or-later
"""Build or update a Blender scene from an exported studio scene.

Everything created here carries a ``vfxts`` tag (project id and role). A second import finds the tagged
data and updates it in place, so nothing is duplicated and the user's own objects are never touched.
"""

import os

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

from . import compat, exchange, surface

TAG = "vfxts"


def tag(block, man, role):
    block[TAG] = "%s:%s" % (man["project"]["id"], role)
    return block


def find(blocks, man, role):
    key = "%s:%s" % (man["project"]["id"], role)
    return next((b for b in blocks if b.library is None and b.get(TAG) == key), None)


def collection(scene, man, role, name, parent=None):
    c = find(bpy.data.collections, man, role)
    if c is None:
        c = tag(bpy.data.collections.new(name), man, role)
    parent = parent or scene.collection
    if c.name not in parent.children and not any(c.name in p.children for p in bpy.data.collections):
        parent.children.link(c)
    return c


def _object(man, role, name, data, coll):
    ob = find(bpy.data.objects, man, role)
    if ob is None:
        ob = tag(bpy.data.objects.new(name, data), man, role)
    elif ob.data is not data:
        old = ob.data
        ob.data = data
        if old and old.users == 0 and isinstance(old, bpy.types.Mesh):
            bpy.data.meshes.remove(old)
    if not ob.users_collection:
        coll.objects.link(ob)
    return ob


def setup_scene(scene, man):
    c, t = man["camera"], man["timing"]
    r = scene.render
    r.resolution_x, r.resolution_y = c["width"], c["height"]
    r.pixel_aspect_x, r.pixel_aspect_y = c["pixel_aspect_x"], c["pixel_aspect_y"]
    fps = t["fps_num"] / t["fps_den"]
    r.fps = max(1, round(fps))
    r.fps_base = r.fps / fps
    scene.frame_start = t["frame_start"]
    scene.frame_end = t["frame_start"] + t["frame_count"] - 1


def import_camera(scene, man, root):
    c = man["camera"]
    with np.load(exchange.safe_join(root, c["file"]), allow_pickle=False) as z:
        frames, mats, lens = z["frames"], z["matrix_world"], z["lens_mm"]
    if mats.shape != (len(frames), 4, 4) or len(frames) != man["timing"]["frame_count"] or not np.isfinite(mats).all():
        raise exchange.ManifestError(["the camera data does not match the manifest"])
    coll = collection(scene, man, "root", "VFX %s" % man["project"]["name"])
    coll = collection(scene, man, "camera", "Solved camera", coll)
    ob = find(bpy.data.objects, man, "camera")
    cam = ob.data if ob else bpy.data.cameras.new("Solved camera")
    ob = _object(man, "camera", "Solved camera", cam, coll)
    cam.type = "PERSP"
    cam.sensor_fit = "HORIZONTAL"
    cam.sensor_width = c["sensor_width_mm"]
    cam.shift_x, cam.shift_y = c["shift_x"], c["shift_y"]
    d = man["scene"]["typical_distance"]
    cam.clip_start, cam.clip_end = d * 0.005, d * 1000
    cam.display_size = d * 0.08
    ob.parent = None
    ob.scale = (1, 1, 1)
    ob.rotation_mode = "QUATERNION"
    quats = np.array([Matrix(m.tolist()).to_quaternion() for m in mats])
    for i in range(1, len(quats)):  # q and -q are the same rotation; keep neighbors on the same side
        if quats[i] @ quats[i - 1] < 0:
            quats[i] *= -1
    compat.set_curves(ob, "Solved camera", "location", frames, mats[:, :3, 3])
    compat.set_curves(ob, "Solved camera", "rotation_quaternion", frames, quats)
    if c.get("variable_focal"):
        compat.set_curves(cam, "Solved lens", "lens", frames, lens)
    else:
        cam.lens = float(lens[0])
    for lock in ("lock_location", "lock_rotation", "lock_scale"):
        setattr(ob, lock, (True, True, True))
    ob.lock_rotation_w = True
    setup_scene(scene, man)
    scene.camera = ob
    return ob


def plate_path(man, root):
    p = man["plate"]
    path = p["path"] if p.get("external") else exchange.safe_join(root, p["path"].replace("{frame:06d}", "%06d" % man["timing"]["frame_start"]))
    if not os.path.exists(path):
        raise exchange.ManifestError(["The footage was not found at %s. Export again after relinking it in the studio." % path])
    return path


def import_footage(scene, man, root):
    if not man.get("plate"):
        return None
    path, t = plate_path(man, root), man["timing"]
    clip = find(bpy.data.movieclips, man, "plate")
    if clip is None:
        clip = tag(bpy.data.movieclips.load(path), man, "plate")
        clip.name = "Footage"
    elif bpy.path.abspath(clip.filepath) != path:
        clip.filepath = path
    clip.frame_start = t["frame_start"]
    # A sequence counts from the number in its file name, a movie from its first frame.
    clip.frame_offset = 0 if man["plate"]["kind"] == "sequence" else int(man["plate"].get("frame_offset", 0))
    cam = find(bpy.data.objects, man, "camera")
    if cam:
        cam.data.show_background_images = True
        bg = next((b for b in cam.data.background_images if b.source == "MOVIE_CLIP" and b.clip == clip), None)
        if bg is None:
            bg = cam.data.background_images.new()
            bg.source = "MOVIE_CLIP"
            bg.clip = clip
        bg.alpha = 1.0
        bg.display_depth = "BACK"
        bg.frame_method = "STRETCH"
    return clip


def _points_group():
    """Geometry nodes that make loose vertices visible as small colored points."""
    g = bpy.data.node_groups.get("VFX points")
    if g:
        return g
    g = bpy.data.node_groups.new("VFX points", "GeometryNodeTree")
    g.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    size = g.interface.new_socket(name="Point size", in_out="INPUT", socket_type="NodeSocketFloat")
    size.min_value = 0
    mat = g.interface.new_socket(name="Material", in_out="INPUT", socket_type="NodeSocketMaterial")
    del mat
    g.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    a, b = g.nodes.new("NodeGroupInput"), g.nodes.new("NodeGroupOutput")
    p, m = g.nodes.new("GeometryNodeMeshToPoints"), g.nodes.new("GeometryNodeSetMaterial")
    for i, n in enumerate((a, p, m, b)):
        n.location = (i * 200, 0)
    g.links.new(a.outputs[0], p.inputs["Mesh"])
    g.links.new(a.outputs[1], p.inputs["Radius"])
    g.links.new(p.outputs[0], m.inputs["Geometry"])
    g.links.new(a.outputs[2], m.inputs["Material"])
    g.links.new(m.outputs[0], b.inputs[0])
    return g


def import_points(scene, man, root):
    if not man.get("points"):
        return None
    with np.load(exchange.safe_join(root, man["points"]["file"]), allow_pickle=False) as z:
        xyz, rgb, conf = z["xyz"].astype(np.float32), z["rgb"], z["confidence"].astype(np.float32)
        kinds = z["object_rgb"] if "object_rgb" in z.files else rgb
    coll = collection(scene, man, "root", "VFX %s" % man["project"]["name"])
    coll = collection(scene, man, "points", "Tracked points", coll)
    me = bpy.data.meshes.new("Tracked points")
    me.vertices.add(len(xyz))
    me.vertices.foreach_set("co", xyz.ravel())
    col = me.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
    lin = (rgb / 255.0) ** 2.2
    col.data.foreach_set("color", np.concatenate([lin, np.ones((len(lin), 1))], 1).astype(np.float32).ravel())
    col = me.color_attributes.new("Object color", "FLOAT_COLOR", "POINT")
    col.data.foreach_set("color", np.concatenate([(kinds / 255.0) ** 2.2, np.ones((len(lin), 1))], 1).astype(np.float32).ravel())
    me.attributes.new("confidence", "FLOAT", "POINT").data.foreach_set("value", conf)
    me.update()
    ob = _object(man, "points", "Tracked points", me, coll)
    ob.hide_render = True
    mat = bpy.data.materials.get("VFX points")
    if mat is None:
        mat = bpy.data.materials.new("VFX points")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        at, em, out = (nt.nodes.new(k) for k in ("ShaderNodeAttribute", "ShaderNodeEmission", "ShaderNodeOutputMaterial"))
        at.attribute_name = "Object color"
        nt.links.new(at.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs[0], out.inputs[0])
    mod = ob.modifiers.get("Show points")
    if mod is None:
        mod = ob.modifiers.new("Show points", "NODES")
        mod.node_group = _points_group()
        for s in mod.node_group.interface.items_tree:
            if s.item_type == "SOCKET" and s.in_out == "INPUT":
                if s.name == "Point size":
                    mod[s.identifier] = man["scene"]["typical_distance"] * 0.003
                elif s.name == "Material":
                    mod[s.identifier] = mat
    return ob


def import_occluders(scene, man, root):
    out = []
    if not man.get("occluders"):
        return out
    coll = collection(scene, man, "root", "VFX %s" % man["project"]["name"])
    coll = collection(scene, man, "occluders", "Occluder geometry", coll)
    for o in man["occluders"]:
        with np.load(exchange.safe_join(root, o["file"]), allow_pickle=False) as z:
            v = z["vertices"]
            f = z["faces"].tolist() if "faces" in z.files else [tuple(range(len(v)))]
        me = bpy.data.meshes.new("Occluder %s" % o["name"])
        me.from_pydata([tuple(p) for p in v.tolist()], [], f)
        me.update()
        new = find(bpy.data.objects, man, "occluder:" + o["id"]) is None
        ob = _object(man, "occluder:" + o["id"], "Occluder %s" % o["name"], me, coll)
        ob.is_holdout = True
        ob.display_type = "WIRE"
        if new or ob.hide_render:  # masks already do this job, with cleaner edges; geometry is an alternative the user turns on
            ob.hide_render = ob.hide_viewport = True
        out.append(ob)
    return out


def load_sequence(man, root, role, name, pattern):
    path = exchange.safe_join(root, pattern.replace("{frame:06d}", "%06d" % man["timing"]["frame_start"]))
    im = find(bpy.data.images, man, role)
    if im is None:
        im = tag(bpy.data.images.load(path, check_existing=False), man, role)
    im.filepath = path
    im.name = name
    im.source = "SEQUENCE"
    im.colorspace_settings.name = "Non-Color"
    return im


def import_masks(scene, man, root):
    st = scene.vfxts
    keep = {x.layer_id: (x.mode, x.bias) for x in st.layers}
    st.layers.clear()
    out = []
    for m in man.get("masks") or []:
        im = load_sequence(man, root, "mask:" + m["id"], "Mask %s" % m["name"], m["pattern"])
        if m.get("distance_map"):
            load_sequence(man, root, "maskz:" + m["id"], "Distance %s" % m["name"], m["distance_map"]["pattern"])
        x = st.layers.add()
        x.name, x.layer_id = m["name"], m["id"]
        x.has_distance = m["depth_mode"] == "distance"
        mode, bias = keep.get(m["id"], ("DISTANCE" if x.has_distance else "FRONT", 0.0))
        x.mode = mode if x.has_distance or mode != "DISTANCE" else "FRONT"
        x.bias = bias
        out.append(im)
    return out


def import_depth(scene, man, root):
    if not man.get("depth"):
        return None
    return load_sequence(man, root, "depth", "Scene depth", man["depth"]["pattern"])


def verify(scene, man, root):
    """Project the reference points through the imported camera and compare with the solver's pixels."""
    cam = find(bpy.data.objects, man, "camera")
    if cam is None:
        raise exchange.ManifestError(["Import the camera first."])
    with np.load(exchange.safe_join(root, man["reference"]), allow_pickle=False) as z:
        fr, xyz, uv = z["frame"], z["xyz"], z["uv"]
    w, h = man["camera"]["width"], man["camera"]["height"]
    now = scene.frame_current
    err = np.empty(len(fr))
    for f in np.unique(fr):
        scene.frame_set(int(f))
        c = cam.evaluated_get(bpy.context.evaluated_depsgraph_get())
        for i in np.flatnonzero(fr == f):
            p = world_to_camera_view(scene, c, Vector(xyz[i]))
            err[i] = np.hypot(p.x * w - uv[i, 0], (1 - p.y) * h - uv[i, 1])
    scene.frame_set(now)
    return {"points": len(err), "mean": float(err.mean()), "max": float(err.max())}


def has_floor(man):
    s = man["scene"]
    return bool(s.get("floor", "detected floor" in s.get("scale_note", "")))


def _corners(ob):
    return np.array([ob.matrix_world @ Vector(c) for c in ob.bound_box])


def place(context, ob, origin, direction):
    """Set an object down on the real surface along a view ray. Returns (kind of surface, sure), or None without tracked points there."""
    man, root = exchange.load(bpy.path.abspath(context.scene.vfxts.path))
    if not man.get("points"):
        raise exchange.ManifestError(["This export has no point cloud. Turn on Point cloud in the studio and export again."])
    with np.load(exchange.safe_join(root, man["points"]["file"]), allow_pickle=False) as z:
        xyz, conf = z["xyz"], z["confidence"]
    if len(xyz) > 200:
        xyz = xyz[conf >= np.quantile(conf, 0.15)]
    from . import model
    solid = model.hit(context, origin, direction)
    if solid:
        position, normal, kind, sure = solid[0], surface.level(solid[1]), "model", True
        if abs(normal[2]) < 0.35:  # the measured wall is a little uneven, the real one stands upright
            normal = np.array([normal[0], normal[1], 0.0]) / np.hypot(normal[0], normal[1])
    else:
        found = surface.surface_at(xyz, origin, direction, has_floor(man))
        if found is None:
            return None
        position, normal, kind, sure = found
    steep = abs(normal[2]) < 0.5 and kind != "point"
    if "vfxts_base" in ob:  # added with a click: it turns to the camera on the ground, and hangs flat on a wall
        r = np.array(ob["vfxts_base"]).reshape(3, 3)
        f = np.array(normal if steep else np.array(origin) - position, float)
        f[2] = 0
        f /= max(np.linalg.norm(f), 1e-9)
        look = np.stack([np.cross([0, 0, 1.0], f) * -1, -f, [0, 0, 1.0]], 1)  # its front, -Y, looks along f
        look[:, 0] = np.cross(look[:, 1], look[:, 2])
        s = ob.scale.copy()
        ob.matrix_world = Matrix.LocRotScale(ob.matrix_world.translation, Matrix((look @ r).tolist()).to_quaternion(), s)
        context.view_layer.update()
    # Scenes without a measured scale can be tiny or huge. An object that would fill the view is made a sensible size.
    size, away = max(ob.dimensions), float(np.linalg.norm(position - np.array(origin)))
    if size > 0.45 * away or (0 < size < 0.004 * away):
        ob.scale = ob.scale * (0.14 * away / size)
        context.view_layer.update()
    m = ob.matrix_world.copy()
    m.translation = m.translation + Vector(surface.rest_on(_corners(ob), position, normal))
    ob.matrix_world = m
    context.view_layer.update()
    return kind, sure


def shadow_floor(context, man, ob):
    """A plane under the object that renders only the shadows falling on it."""
    c = _corners(ob)
    half = 6 * float((c.max(0) - c.min(0)).max())
    v = [(-half, -half, 0), (half, -half, 0), (half, half, 0), (-half, half, 0)]
    role = "shadow:" + ob.name
    me = bpy.data.meshes.new("Shadow floor")
    me.from_pydata(v, [], [(0, 1, 2, 3)])
    me.update()
    coll = collection(context.scene, man, "root", "VFX %s" % man["project"]["name"])
    floor = _object(man, role, "Shadow floor", me, coll)
    middle = (c.min(0) + c.max(0)) / 2
    floor.location = (middle[0], middle[1], c[:, 2].min())
    floor.is_shadow_catcher = True
    floor.display_type = "BOUNDS"
    floor.hide_select = True
    return floor
