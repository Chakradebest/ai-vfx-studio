# SPDX-License-Identifier: GPL-3.0-or-later
"""VFX Tracking Studio: bring solved shots from the desktop studio into Blender."""

import os

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)
from bpy_extras import view3d_utils
from bpy_extras.io_utils import ImportHelper

from . import compositor, exchange, importer, light, link, model, moves, physics

NEEDS = (0, 3)  # exports of older studios lack things this add-on uses


def _model(self, context):
    model.set_mode(context.scene, self.model_mode)
    compositor.sync(context.scene)


def _lit(self, context):
    model.set_lit(self.model_lit)


def _sync(self, context):
    compositor.sync(self.id_data)


def _depth(self, context):
    scene = self.id_data
    if compositor.exists(scene):
        try:
            man, root = exchange.load(bpy.path.abspath(self.path))
            compositor.build(scene, man, root)
        except (exchange.ManifestError, OSError):
            compositor.sync(scene)


def _dots(self, context):
    m = bpy.data.materials.get("VFX points")
    n = next((n for n in m.node_tree.nodes if n.type == "ATTRIBUTE"), None) if m else None
    if n:
        n.attribute_name = "Object color" if self.dots == "OBJECT" else "Color"


class VFXTS_Physics(bpy.types.PropertyGroup):
    kind: EnumProperty(name="Is", items=physics.KINDS, default="SOLID")
    weight: EnumProperty(name="Weight", items=[(k, n, d) for k, n, d, _ in physics.WEIGHT], default="WOOD")
    wobble: FloatProperty(name="Softness", default=0.6, min=0, max=1, subtype="FACTOR", description="How far and how slowly jelly wobbles")


class VFXTS_Layer(bpy.types.PropertyGroup):
    layer_id: StringProperty()
    has_distance: BoolProperty()
    mode: EnumProperty(name="Order", update=_sync, items=[
        ("DISTANCE", "By distance", "Covers only 3D objects that are farther away than this layer"),
        ("FRONT", "Always in front", "Covers every 3D object"),
        ("OFF", "Off", "Does not cover anything"),
    ], default="FRONT")
    bias: FloatProperty(name="Distance offset", subtype="DISTANCE", update=_sync,
                        description="Moves the layer nearer (negative) or farther when objects sort wrongly against it")


class VFXTS_State(bpy.types.PropertyGroup):
    path: StringProperty(name="Scene", subtype="FILE_PATH")
    layers: CollectionProperty(type=VFXTS_Layer)
    active_layer: IntProperty()
    use_depth: BoolProperty(name="Use estimated depth", update=_depth,
                            description="Also hide 3D objects behind surfaces found by AI depth. Approximate")
    depth_tolerance: FloatProperty(name="Tolerance", default=0.03, min=0, soft_max=0.3, subtype="FACTOR", update=_sync,
                                   description="How much farther than the real surface an object must be before it is hidden")
    depth_softness: FloatProperty(name="Softness", default=0.04, min=0.001, soft_max=0.3, subtype="FACTOR", update=_sync)
    match_colors: BoolProperty(name="Keep footage colors", default=True,
                               description="Sets the view transform to Standard so the footage looks as it was filmed")
    summary: StringProperty()
    old_export: BoolProperty()
    slack: FloatProperty()
    dots: EnumProperty(name="Dots", update=_dots, default="OBJECT", items=[("OBJECT", "By object", "Orange ground, blue buildings, green trees, red cars, and a color of its own for everything else"),
                                                                           ("FOOTAGE", "As filmed", "The colors of the footage")])
    floor: BoolProperty(default=True)
    has_model: BoolProperty()
    verified: StringProperty()
    model_mode: EnumProperty(name="In renders", update=_model, default="OFF", items=[
        ("MODEL", "Visible", model.MODES["MODEL"]), ("HIDE_BEHIND", "Hides what is behind it", model.MODES["HIDE_BEHIND"]),
        ("SHADOWS", "Catches shadows", model.MODES["SHADOWS"]), ("OFF", "Not rendered", model.MODES["OFF"])])
    model_lit: BoolProperty(name="Lit by my lamps", update=_lit,
                            description="Off: the scene looks as filmed. On: your lamps light it, for moving the sun or showing the scene at night")


def _load(op, context):
    try:
        return exchange.load(bpy.path.abspath(context.scene.vfxts.path))
    except exchange.ManifestError as e:
        op.report({"ERROR"}, "This scene cannot be used: " + "; ".join(e.problems[:3]))
    return None, None


def run_import(scene, man, root, what):
    """what is a set of CAMERA, FOOTAGE, POINTS, MASKS, DEPTH, OCCLUDERS, COMPOSITE, MODEL."""
    done = []
    if "CAMERA" in what:
        importer.import_camera(scene, man, root)
        done.append("camera")
    if "FOOTAGE" in what and importer.import_footage(scene, man, root):
        done.append("footage")
    if "POINTS" in what and importer.import_points(scene, man, root):
        done.append("%d points" % man["points"]["count"])
    if "MASKS" in what:
        n = len(importer.import_masks(scene, man, root))
        if n:
            done.append("%d mask%s" % (n, "" if n == 1 else "s"))
    if "DEPTH" in what and importer.import_depth(scene, man, root):
        done.append("depth")
    if "OCCLUDERS" in what:
        n = len(importer.import_occluders(scene, man, root))
        if n:
            done.append("%d occluder%s" % (n, "" if n == 1 else "s"))
    if "MODEL" in what:
        n = len(model.import_model(scene, man, root))
        if n:
            done.append("a scene of %d objects" % n)
    if "MOVES" in what:
        n = len(moves.import_moves(scene, man, root))
        if n:
            done.append("%d moving thing%s" % (n, "" if n == 1 else "s"))
    if "LIGHT" in what:
        light.apply(scene, man, root)
        done.append("light")
    scene.vfxts.slack = 3.0 * float((man.get("model") or {}).get("voxel") or 0.0)
    if "COMPOSITE" in what and man.get("plate"):
        compositor.build(scene, man, root)
        done.append("compositing")
    scene.vfxts.summary = man["project"]["name"]
    scene.vfxts.floor = importer.has_floor(man)
    scene.vfxts.has_model = bool(man.get("model"))
    try:
        v = tuple(int(x) for x in str(man["generator"]["version"]).split(".")[:2])
    except (KeyError, ValueError):
        v = (0, 0)
    scene.vfxts.old_export = v < NEEDS
    return done


ALL = {"CAMERA", "FOOTAGE", "POINTS", "MASKS", "DEPTH", "OCCLUDERS", "COMPOSITE", "MOVES"}


class VFXTS_OT_import_project(bpy.types.Operator, ImportHelper):
    """Import a scene exported by the studio"""
    bl_idname = "vfxts.import_project"
    bl_label = "Import project"
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".json"
    filter_glob: StringProperty(default="scene.json", options={"HIDDEN"})

    def execute(self, context):
        context.scene.vfxts.path = self.filepath
        man, root = _load(self, context)
        if man is None:
            return {"CANCELLED"}
        try:
            done = run_import(context.scene, man, root, ALL)
            r = importer.verify(context.scene, man, root)
        except (exchange.ManifestError, RuntimeError, OSError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        context.scene.vfxts.verified = "%.3f px average, %.3f px largest" % (r["mean"], r["max"])
        if man.get("masks") and man.get("plate"):
            live(context)
        if context.scene.vfxts.old_export:
            self.report({"WARNING"}, "This export was made by an older studio, so its masks are less exact. Press Export again in the VFX Studio tab")
            return {"FINISHED"}
        self.report({"INFO"}, "Imported " + ", ".join(done))
        return {"FINISHED"}


class VFXTS_OT_import_part(bpy.types.Operator):
    """Import or refresh one part of the project"""
    bl_idname = "vfxts.import_part"
    bl_label = "Import part"
    bl_options = {"REGISTER", "UNDO"}
    part: EnumProperty(items=[(k, k.title(), "") for k in sorted(ALL | {"MODEL", "LIGHT"})] + [("ALL", "All", "")])

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path)

    @classmethod
    def description(cls, context, p):
        return {"ALL": "Read the export again and update everything. Your own objects stay as they are",
                "MODEL": "Bring in the reconstructed scene: one textured mesh for every building, tree, car and so on",
                "COMPOSITE": "Create nodes that put rendered objects into the footage, behind the masked foreground",
                }.get(p.part, "Import or refresh this part of the project")

    def execute(self, context):
        man, root = _load(self, context)
        if man is None:
            return {"CANCELLED"}
        try:
            whole = ALL | ({"MODEL"} if model.objects(context.scene) else set()) | ({"LIGHT"} if light._sun(man) else set())  # large, so it is only refreshed when it is there
            done = run_import(context.scene, man, root, whole if self.part == "ALL" else {self.part})
        except (exchange.ManifestError, RuntimeError, OSError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        if not done:
            self.report({"WARNING"}, "This project does not contain that part. Include it in the studio's export.")
            return {"CANCELLED"}
        self.report({"INFO"}, "Updated " + ", ".join(done))
        return {"FINISHED"}


class VFXTS_OT_verify(bpy.types.Operator):
    """Check that the imported camera sees tracked points exactly where the solver does"""
    bl_idname = "vfxts.verify"
    bl_label = "Check alignment"

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path)

    def execute(self, context):
        man, root = _load(self, context)
        if man is None:
            return {"CANCELLED"}
        try:
            r = importer.verify(context.scene, man, root)
        except exchange.ManifestError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        context.scene.vfxts.verified = "%.3f px average, %.3f px largest" % (r["mean"], r["max"])
        ok = r["max"] < 0.5
        self.report({"INFO"} if ok else {"WARNING"},
                    "Camera %s: %s" % ("matches the solve" if ok else "differs from the solve. Update the assets", context.scene.vfxts.verified))
        return {"FINISHED"}


class VFXTS_OT_holdout(bpy.types.Operator):
    """Use the selected meshes as invisible stand-ins for real objects. They hide 3D objects behind them"""
    bl_idname = "vfxts.make_holdout"
    bl_label = "Use selection as occluder"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return any(o.type == "MESH" for o in context.selected_objects)

    def execute(self, context):
        obs = [o for o in context.selected_objects if o.type == "MESH"]
        for o in obs:
            o.is_holdout = True
            o.hide_render = o.hide_viewport = False
            o.display_type = "WIRE"
        self.report({"INFO"}, "%d object%s now hide what is behind them" % (len(obs), "" if len(obs) == 1 else "s"))
        return {"FINISHED"}


def _views(context):
    return [a.spaces.active for w in context.window_manager.windows for a in w.screen.areas if a.type == "VIEW_3D"]


def view(context, what):
    """FAST: the finished picture without real shadows. RENDER: with them, by Cycles. SCENE: walk around in the reconstructed scene.

    Blender's normal view knows nothing of masks, so the first two show what the compositor makes of footage, objects and masks.
    """
    n, scene = 0, context.scene
    for s in _views(context):
        n += 1
        s.shading.use_compositor = "DISABLED" if what == "SCENE" else "CAMERA"
        if what == "SCENE":
            s.shading.type, s.shading.light, s.shading.color_type = "SOLID", "STUDIO", "TEXTURE"
            if s.region_3d.view_perspective == "CAMERA":
                s.region_3d.view_perspective = "PERSP"
        else:
            s.shading.type = "MATERIAL" if what == "FAST" else "RENDERED"
            s.region_3d.view_perspective = "CAMERA"
            if what == "FAST":
                s.shading.use_scene_lights = s.shading.use_scene_world = light_ready(scene)
    for ob in scene.objects:  # the dots, and in the fast view the filmed surfaces, would be drawn over the footage
        tag = str(ob.get(importer.TAG, ""))
        if tag.endswith(":points"):
            ob.hide_set(what != "SCENE")
        elif ":model:" in tag or ":move:" in tag:
            ob.hide_set(what == "FAST")
    return n


def live(context, on=True):
    return view(context, "FAST" if on else "SCENE")


def light_ready(scene):
    return any(str(o.get(importer.TAG, "")).endswith(":sun") for o in scene.objects)


class VFXTS_OT_view(bpy.types.Operator):
    """What the 3D view shows"""
    bl_idname = "vfxts.view"
    bl_label = "Show"
    what: EnumProperty(items=[("FAST", "Fast", ""), ("RENDER", "Rendered", ""), ("SCENE", "3D scene", "")])

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path)

    @classmethod
    def description(cls, context, p):
        return {"FAST": "Footage, your objects and the masks together, fast enough to work in", "RENDER": "The same with real light, shadows and reflections. Slower",
                "SCENE": "Leave the camera and look at the reconstructed scene from all sides"}[p.what]

    def execute(self, context):
        view(context, self.what)
        return {"FINISHED"}


class VFXTS_OT_live(bpy.types.Operator):
    """Show the masks in the 3D view, as in the finished render. Works through the solved camera"""
    bl_idname = "vfxts.live_masks"
    bl_label = "Show masks in the view"

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path)

    def execute(self, context):
        on = not any(s.shading.use_compositor != "DISABLED" and s.shading.type in {"MATERIAL", "RENDERED"} for s in _views(context))
        live(context, on)
        return {"FINISHED"}


# --- work for the studio -------------------------------------------------------
_job = None  # (link.Job, scene name, what to do with the result)
_said = ""


def _ask(op, context, name, params, done):
    global _job, _said
    if _job:
        op.report({"WARNING"}, "The studio is still busy with the last request")
        return {"CANCELLED"}
    man, root = _load(op, context)
    if man is None:
        return {"CANCELLED"}
    if link.command() is None:
        op.report({"ERROR"}, "VFX Studio was not found on this computer. Open it once, then try again")
        return {"CANCELLED"}
    project = link.project_of(root)
    if project is None:
        op.report({"ERROR"}, "The studio project of this export was not found. Do this in the studio, then export again")
        return {"CANCELLED"}
    try:
        _job = link.Job(project, name, dict(params, **({"export": root} if name == "track_move" else {"target": root}))), context.scene.name, done
    except OSError as e:
        op.report({"ERROR"}, "The studio could not be started: %s" % e)
        return {"CANCELLED"}
    _said = ""
    bpy.app.timers.register(_poll, first_interval=0.3)
    return {"FINISHED"}


def _redraw():
    for w in bpy.context.window_manager.windows:
        for a in w.screen.areas:
            if a.type == "VIEW_3D":
                a.tag_redraw()


def _poll():
    global _job, _said
    if _job is None:
        return None
    job, scene, done = _job
    end = job.poll()
    _redraw()
    if end is None:
        return 0.3
    _job = None
    kind, data = end
    if kind == "error":
        _said = str(data)
        return None
    s = bpy.data.scenes.get(scene)
    if s:
        try:
            _said = done(s, data) or ""
        except (exchange.ManifestError, RuntimeError, OSError) as e:
            _said = str(e)
    _redraw()
    return None


def _moved(scene, data):
    man, root = exchange.load(bpy.path.abspath(scene.vfxts.path))
    what = {"MASKS", "OCCLUDERS", "MOVES", "COMPOSITE"} | ({"MODEL"} if model.objects(scene) else set())
    run_import(scene, man, root, what)
    d = data["move"]
    e = d["facts"]["error_px"]
    return "%s: followed on %d frames, %s" % (d["name"], d["last"] - d["first"] + 1, "%.2f px error" % e if e is not None else "roughly, from its outline")


def _again(scene, data):
    man, root = exchange.load(bpy.path.abspath(scene.vfxts.path))
    run_import(scene, man, root, ALL | ({"MODEL"} if model.objects(scene) else set()))
    return "The export is up to date"


class VFXTS_OT_export_again(bpy.types.Operator):
    """Let the studio on this computer write this export anew, with everything the current version can do. Then it is imported again"""
    bl_idname = "vfxts.export_again"
    bl_label = "Export again"

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path) and _job is None

    def execute(self, context):
        return _ask(self, context, "export", {}, _again)


class VFXTS_OT_stop(bpy.types.Operator):
    """Stop what the studio is doing"""
    bl_idname = "vfxts.stop_job"
    bl_label = "Stop"

    def execute(self, context):
        global _job, _said
        if _job:
            _job[0].cancel()
            _job, _said = None, "Stopped"
        return {"FINISHED"}


def _frame_box(context, region, r3d):
    """The picture of the solved camera on the screen: left, bottom, width, height."""
    cam = context.scene.camera
    q = [view3d_utils.location_3d_to_region_2d(region, r3d, cam.matrix_world @ p) for p in cam.data.view_frame(scene=context.scene)]
    if any(p is None for p in q):
        return None
    x, y = [p.x for p in q], [p.y for p in q]
    return min(x), min(y), max(x) - min(x), max(y) - min(y)


class VFXTS_OT_mark_move(bpy.types.Operator):
    """Drag a box around something in the footage that moves. The studio finds out how it moves and what shape it has"""
    bl_idname = "vfxts.mark_move"
    bl_label = "Mark a moving thing"

    stands: EnumProperty(name="Contact", items=[("auto", "Find out", ""), ("ground", "It stays on the ground", ""), ("free", "It flies, falls or is carried", "")], default="auto")

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path) and _job is None and context.scene.camera is not None

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"ERROR"}, "Use this in the 3D view")
            return {"CANCELLED"}
        if context.space_data.region_3d.view_perspective != "CAMERA":
            context.space_data.region_3d.view_perspective = "CAMERA"
        self.region = next(r for r in context.area.regions if r.type == "WINDOW")
        self.a = self.b = None
        self.draw_on = bpy.types.SpaceView3D.draw_handler_add(self._draw, (), "WINDOW", "POST_PIXEL")
        context.window.cursor_modal_set("CROSSHAIR")
        context.workspace.status_text_set("Drag a box around the thing that moves    Esc: cancel")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _draw(self):
        if self.a is None or self.b is None:
            return
        import gpu
        from gpu_extras.batch import batch_for_shader
        (x0, y0), (x1, y1) = self.a, self.b
        sh = gpu.shader.from_builtin("UNIFORM_COLOR")
        gpu.state.blend_set("ALPHA")
        sh.uniform_float("color", (1, 0.2, 0.2, 0.15))
        batch_for_shader(sh, "TRI_FAN", {"pos": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]}).draw(sh)
        sh.uniform_float("color", (1, 0.25, 0.25, 1))
        batch_for_shader(sh, "LINE_LOOP", {"pos": [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]}).draw(sh)
        gpu.state.blend_set("NONE")

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"}:
            return self._end(context, {"CANCELLED"})
        at = (event.mouse_x - self.region.x, event.mouse_y - self.region.y)
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            self.a = self.b = at
        elif event.type == "MOUSEMOVE" and self.a:
            self.b = at
            context.area.tag_redraw()
        elif event.type == "LEFTMOUSE" and event.value == "RELEASE" and self.a:
            f = _frame_box(context, self.region, context.space_data.region_3d)
            (x0, x1), (y0, y1) = sorted((self.a[0], at[0])), sorted((self.a[1], at[1]))
            if f is None or x1 - x0 < 5 or y1 - y0 < 5:
                self.a = None
                return {"RUNNING_MODAL"}
            box = [(x0 - f[0]) / f[2], 1 - (y1 - f[1]) / f[3], (x1 - f[0]) / f[2], 1 - (y0 - f[1]) / f[3]]
            return self._end(context, mark(self, context, box, self.stands))
        elif event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"}:
            return {"PASS_THROUGH"}
        return {"RUNNING_MODAL"}

    def _end(self, context, result):
        bpy.types.SpaceView3D.draw_handler_remove(self.draw_on, "WINDOW")
        context.window.cursor_modal_restore()
        context.workspace.status_text_set(None)
        context.area.tag_redraw()
        return result


def mark(op, context, box, stands="auto"):
    """box is x0, y0, x1, y1 in the picture, 0..1 from the top left."""
    box = [min(1.0, max(0.0, v)) for v in box]
    if box[2] - box[0] < 0.004 or box[3] - box[1] < 0.004:
        op.report({"WARNING"}, "The box is outside the picture")
        return {"CANCELLED"}
    man, _ = _load(op, context)
    if man is None:
        return {"CANCELLED"}
    f = context.scene.frame_current - man["timing"]["frame_start"] + man["source"]["first_frame"]
    if not man["source"]["first_frame"] <= f <= man["source"]["last_frame"]:
        op.report({"WARNING"}, "Go to a frame of the footage first")
        return {"CANCELLED"}
    return _ask(op, context, "track_move", {"frame": f, "box": box, "flat": True, "stands": stands}, _moved)


class VFXTS_OT_object_moves(bpy.types.Operator):
    """The selected object of the reconstructed scene moves in the footage. Go to a frame where it is clearly visible first"""
    bl_idname = "vfxts.object_moves"
    bl_label = "The selected object moves"

    @classmethod
    def poll(cls, context):
        o = context.active_object
        return _job is None and context.scene.camera is not None and o is not None and ":model:" in str(o.get(importer.TAG, ""))

    def execute(self, context):
        from bpy_extras.object_utils import world_to_camera_view
        ob = context.active_object
        q = [world_to_camera_view(context.scene, context.scene.camera, ob.matrix_world @ v.co) for v in ob.data.vertices[:: max(1, len(ob.data.vertices) // 2000)]]
        q = [(p.x, 1 - p.y) for p in q if p.z > 0 and -0.2 < p.x < 1.2 and -0.2 < p.y < 1.2]
        if len(q) < 8:
            self.report({"WARNING"}, "It is not visible on this frame. Go to a frame that shows it")
            return {"CANCELLED"}
        x, y = [p[0] for p in q], [p[1] for p in q]
        return mark(self, context, [min(x) - 0.01, min(y) - 0.01, max(x) + 0.01, max(y) + 0.01])


# --- light and physics ----------------------------------------------------------
class VFXTS_OT_match_light(bpy.types.Operator):
    """Light your objects like the footage: the sun where it stood, the sky, reflections of the real place, and shadows that fall on the real surfaces. Renders with Cycles"""
    bl_idname = "vfxts.match_light"
    bl_label = "Match light and shadows"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path)

    def execute(self, context):
        man, root = _load(self, context)
        if man is None:
            return {"CANCELLED"}
        scene = context.scene
        try:
            if man.get("model") and not model.objects(scene):
                model.import_model(scene, man, root)
            d = light.apply(scene, man, root)
        except (exchange.ManifestError, RuntimeError, OSError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        scene.vfxts.model_mode = "SHADOWS"
        light.cycles(scene)
        if not man.get("model") and _own(context.active_object):
            importer.shadow_floor(context, man, context.active_object)
        other = light.lamps(scene, man)
        text = {"flight record": "The sun stands where it stood during the flight", "picture": "The sun was found from the shadows in the footage"}.get(d.get("source"), "No clear sun was found, so the light is soft")
        if not man.get("model"):
            text = "Build the scene in the studio and export again to get the real light. Until then the light is soft"
        if other:
            text += ". Your own lamp %s shines too. Turn it off if it is too bright" % other[0].name
        self.report({"INFO"} if man.get("model") else {"WARNING"}, text)
        return {"FINISHED"}


class VFXTS_OT_physics(bpy.types.Operator):
    """Let your objects fall, stand on real surfaces, ride on moving things and be knocked over by them. Press again after every change"""
    bl_idname = "vfxts.physics"
    bl_label = "Calculate physics"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path)

    def execute(self, context):
        man, root = _load(self, context)
        if man is None:
            return {"CANCELLED"}
        if man.get("model") and not model.objects(context.scene):
            model.import_model(context.scene, man, root)
        wm = context.window_manager
        wm.progress_begin(0, 100)
        try:
            r = physics.bake(context, man, lambda f: wm.progress_update(int(100 * f)))
        except RuntimeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            wm.progress_end()
        if r is None:
            self.report({"WARNING"}, "Add an object of your own first, for example with Shift A")
            return {"CANCELLED"}
        self.report({"INFO"}, "Calculated for %d object%s and %d moving thing%s. Play the scene" % (r["objects"], "" if r["objects"] == 1 else "s", r["real"], "" if r["real"] == 1 else "s"))
        return {"FINISHED"}


class VFXTS_OT_no_physics(bpy.types.Operator):
    """Remove the calculated movement. Your objects go back to where you put them"""
    bl_idname = "vfxts.no_physics"
    bl_label = "Remove physics"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.scene.rigidbody_world is not None

    def execute(self, context):
        physics.clear(context.scene)
        return {"FINISHED"}


def _own(ob):
    return ob is not None and importer.TAG not in ob and not ob.get("vfxts_core") and ob.type not in {"CAMERA", "LIGHT"}


class VFXTS_OT_place(bpy.types.Operator):
    """Click a spot in the footage. The selected object is set down on the real surface there, so it stays locked to it"""
    bl_idname = "vfxts.place"
    bl_label = "Place on footage"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path) and _own(context.active_object)

    def invoke(self, context, event):
        if context.area is None or context.area.type != "VIEW_3D":
            self.report({"ERROR"}, "Use this in the 3D view")
            return {"CANCELLED"}
        r3d = context.space_data.region_3d
        if r3d.view_perspective != "CAMERA":  # the footage is only visible through the solved camera
            r3d.view_perspective = "CAMERA"
        self.region = next(r for r in context.area.regions if r.type == "WINDOW")
        context.window.cursor_modal_set("CROSSHAIR")
        context.workspace.status_text_set("Click on a surface where the object should stand, not on its edge    Esc: cancel")
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"}:
            return self._end(context, {"CANCELLED"})
        if event.type != "LEFTMOUSE" or event.value != "PRESS":
            return {"PASS_THROUGH"} if event.type in {"MIDDLEMOUSE", "WHEELUPMOUSE", "WHEELDOWNMOUSE"} else {"RUNNING_MODAL"}
        xy = (event.mouse_x - self.region.x, event.mouse_y - self.region.y)
        r3d = context.space_data.region_3d
        origin = view3d_utils.region_2d_to_origin_3d(self.region, r3d, xy)
        direction = view3d_utils.region_2d_to_vector_3d(self.region, r3d, xy)
        try:
            hit = importer.place(context, context.active_object, origin, direction)
        except exchange.ManifestError as e:
            self.report({"ERROR"}, "; ".join(e.problems))
            return self._end(context, {"CANCELLED"})
        if hit is None:
            self.report({"WARNING"}, "There are no tracked points here. Click nearer to some dots")
            return {"RUNNING_MODAL"}
        kind, sure = hit
        text = {"floor": "Standing on the floor", "surface": "Standing on the surface", "model": "Standing on the reconstructed scene", "point": "Placed at the distance of the nearest tracked point"}[kind]
        if context.active_object.animation_data and context.active_object.animation_data.action:
            text += ". It has an animation of its own, which can still move it"
        if not sure and kind != "point":
            text += ". Not certain, there is another surface close by. If the object slides, place it again farther from the edge"
        self.report({"INFO"} if sure else {"WARNING"}, text)
        return self._end(context, {"FINISHED"})

    def _end(self, context, result):
        context.window.cursor_modal_restore()
        context.workspace.status_text_set(None)
        return result


class VFXTS_OT_shadows(bpy.types.Operator):
    """Add an invisible floor under the selected object that shows only its shadow on the footage. Uses the Cycles renderer"""
    bl_idname = "vfxts.shadow_floor"
    bl_label = "Add shadow on the ground"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path) and _own(context.active_object)

    def execute(self, context):
        man, _ = _load(self, context)
        if man is None:
            return {"CANCELLED"}
        importer.shadow_floor(context, man, context.active_object)
        context.scene.render.engine = "CYCLES"
        self.report({"INFO"}, "Shadows fall on the ground in the Cycles render. Turn your light to match the footage")
        return {"FINISHED"}


class VFXTS_UL_layers(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_prop, index=0, flt_flag=0):
        row = layout.row(align=True)
        row.label(text=item.name, icon="MOD_MASK")
        row.prop(item, "mode", text="")


class VFXTS_PT_main(bpy.types.Panel):
    bl_label = "VFX Tracking Studio"
    bl_idname = "VFXTS_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "VFX Studio"

    def draw(self, context):
        col, st = self.layout.column(), context.scene.vfxts
        col.operator("vfxts.import_project", icon="IMPORT", text="Import project" if not st.path else "Import another project")
        if not st.path:
            return
        col.label(text=st.summary or os.path.basename(os.path.dirname(st.path)), icon="CHECKMARK")
        if st.old_export:
            box = col.box().column()
            box.label(text="Made by an older studio:", icon="ERROR")
            box.label(text="masks are less exact.")
            box.operator("vfxts.export_again", icon="FILE_REFRESH")
        else:
            col.operator("vfxts.import_part", icon="FILE_REFRESH", text="Update imported assets").part = "ALL"
        if _job:
            row = col.row(align=True)
            row.progress(factor=_job[0].fraction, text=_job[0].text)
            row.operator("vfxts.stop_job", text="", icon="X")
        elif _said:
            for i, line in enumerate(_wrap(_said, max(18, int(context.region.width / 8.5)))):
                col.label(text=line, icon="INFO" if i == 0 else "BLANK1")
        col.separator()
        col.label(text="Show in the 3D view")
        row = col.row(align=True)
        s = context.space_data.shading
        now = "SCENE" if s.use_compositor == "DISABLED" or s.type not in {"MATERIAL", "RENDERED"} else "RENDER" if s.type == "RENDERED" else "FAST"
        for k, t in (("FAST", "Fast"), ("RENDER", "Rendered"), ("SCENE", "3D scene")):
            row.operator("vfxts.view", text=t, depress=now == k).what = k


def _wrap(text, n):
    out, line = [], ""
    for w in text.split():
        if line and len(line) + len(w) + 1 > n:
            out.append(line)
            line = w
        else:
            line = (line + " " + w).strip()
    return [*out, line]


class VFXTS_PT_moves(bpy.types.Panel):
    bl_label = "Moving things"
    bl_parent_id = "VFXTS_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path)

    def draw(self, context):
        col = self.layout.column()
        big = col.column()
        big.scale_y = 1.4
        big.operator("vfxts.mark_move", icon="TRACKING")
        o = context.active_object
        if o is not None and ":model:" in str(o.get(importer.TAG, "")):
            col.operator("vfxts.object_moves", icon="OBJECT_DATA", text="“%s” moves" % o.name)
        found = moves.objects(context.scene)
        for ob in found:
            col.label(text=ob.name, icon="CON_FOLLOWPATH")
        if not found:
            col.label(text="Drag a box around what moves", icon="INFO")


class VFXTS_PT_light(bpy.types.Panel):
    bl_label = "Light and shadows"
    bl_parent_id = "VFXTS_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path)

    def draw(self, context):
        col = self.layout.column()
        big = col.column()
        big.scale_y = 1.4
        big.operator("vfxts.match_light", icon="LIGHT_SUN")
        sun = next((o for o in context.scene.objects if str(o.get(importer.TAG, "")).endswith(":sun")), None)
        if sun:
            col.prop(sun.data, "energy", text="Sun")
            col.prop(sun.data, "angle", text="Shadow softness")
            w = context.scene.world
            n = w.node_tree.nodes.get("Sky light") if w and w.node_tree else None
            if n:
                col.prop(n.inputs[1], "default_value", text="Sky")
            col.prop(sun, "rotation_euler", index=2, text="Turn the sun")


class VFXTS_PT_physics(bpy.types.Panel):
    bl_label = "Physics"
    bl_parent_id = "VFXTS_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path)

    def draw(self, context):
        col, o = self.layout.column(), context.active_object
        if _own(o) and o.type == "MESH":
            col.label(text=o.name, icon="MESH_DATA")
            col.prop(o.vfxts_physics, "kind")
            if o.vfxts_physics.kind in {"SOLID", "JELLY"}:
                col.prop(o.vfxts_physics, "weight")
            if o.vfxts_physics.kind == "JELLY":
                col.prop(o.vfxts_physics, "wobble")
        else:
            col.label(text="Select an object of your own", icon="INFO")
        big = col.column()
        big.scale_y = 1.4
        big.operator("vfxts.physics", icon="PHYSICS")
        if context.scene.rigidbody_world:
            col.operator("vfxts.no_physics", icon="X")


class VFXTS_PT_model(bpy.types.Panel):
    bl_label = "Reconstructed scene"
    bl_parent_id = "VFXTS_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path)

    def draw(self, context):
        col, st = self.layout.column(), context.scene.vfxts
        n = len(model.objects(context.scene))
        col.operator("vfxts.import_part", icon="SCENE_DATA", text="Import the scene" if not n else "Update the scene").part = "MODEL"
        if n:
            col.label(text="%d objects" % n, icon="OUTLINER_COLLECTION")
            col.prop(st, "model_mode")
            col.prop(st, "model_lit")
        elif not st.has_model:
            col.label(text="Build it in the studio first, under Scene", icon="INFO")


class VFXTS_PT_parts(bpy.types.Panel):
    bl_label = "Import separately"
    bl_parent_id = "VFXTS_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path)

    def draw(self, context):
        self.layout.prop(context.scene.vfxts, "dots")
        self.layout.operator("vfxts.shadow_floor", icon="MESH_PLANE")
        g = self.layout.grid_flow(columns=2, align=True, even_columns=True)
        for part, text, icon in (("CAMERA", "Solved camera", "CAMERA_DATA"), ("POINTS", "Point cloud", "OUTLINER_OB_POINTCLOUD"),
                                 ("FOOTAGE", "Footage", "SEQUENCE"), ("MASKS", "Masks", "MOD_MASK"),
                                 ("DEPTH", "Depth maps", "TEXTURE"), ("OCCLUDERS", "Occluders", "MESH_PLANE")):
            g.operator("vfxts.import_part", text=text, icon=icon).part = part


class VFXTS_PT_place(bpy.types.Panel):
    bl_label = "Place objects"
    bl_parent_id = "VFXTS_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path)

    def draw(self, context):
        col = self.layout.column()
        if not _own(context.active_object):
            col.label(text="Add or select an object first", icon="INFO")
        big = col.column()
        big.scale_y = 1.4
        big.operator("vfxts.place", icon="SNAP_FACE")
        if not context.scene.vfxts.floor:
            col.label(text="No floor was found in this shot.", icon="ERROR")
            col.label(text="Always use Place on footage here.")


class VFXTS_PT_occlusion(bpy.types.Panel):
    bl_label = "Occlusion"
    bl_parent_id = "VFXTS_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path)

    def draw(self, context):
        st, col = context.scene.vfxts, self.layout.column()
        col.operator("vfxts.import_part", icon="NODE_COMPOSITING", text="Create compositing setup").part = "COMPOSITE"
        col.prop(st, "match_colors")
        if len(st.layers):
            col.template_list("VFXTS_UL_layers", "", st, "layers", st, "active_layer", rows=3)
            x = st.layers[min(st.active_layer, len(st.layers) - 1)]
            if x.mode == "DISTANCE":
                col.prop(x, "bias")
            elif x.mode == "FRONT" and not x.has_distance:
                col.label(text="Distance unknown: covers everything", icon="INFO")
        else:
            col.label(text="No mask layers in this project", icon="INFO")
        col.separator()
        col.prop(st, "use_depth")
        if st.use_depth:
            col.prop(st, "depth_tolerance")
            col.prop(st, "depth_softness")
        col.separator()
        col.operator("vfxts.make_holdout", icon="HOLDOUT_ON")


class VFXTS_PT_diagnostics(bpy.types.Panel):
    bl_label = "Project diagnostics"
    bl_parent_id = "VFXTS_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_options = {"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path)

    def draw(self, context):
        st, col = context.scene.vfxts, self.layout.column(align=True)
        info = _diagnostics(bpy.path.abspath(st.path))
        for text, icon in info:
            col.label(text=text, icon=icon)
        col.separator()
        col.operator("vfxts.verify", icon="CON_CAMERASOLVER")
        if st.verified:
            col.label(text=st.verified)


_diag_cache = {}


def _diagnostics(path):
    """Read at most once per change of the file; panels redraw often."""
    try:
        key = (path, os.path.getmtime(path if os.path.isfile(path) else os.path.join(path, exchange.MANIFEST_NAME)))
    except OSError:
        return [("The export folder was not found", "ERROR")]
    if key not in _diag_cache:
        _diag_cache.clear()
        try:
            m, _ = exchange.load(path)
            s, c, t = m["solve"]["metrics"], m["camera"], m["timing"]
            out = [("Solve: %s, %.2f px error" % (s["quality"], s["rms_px"]), "CHECKMARK" if s["quality"] == "good" else "ERROR"),
                   ("%d frames at %.3f fps" % (t["frame_count"], t["fps_num"] / t["fps_den"]), "TIME"),
                   ("%.1f mm lens, %s confidence" % (c["lens_mm"], c["focal_confidence"]), "CAMERA_DATA"),
                   ("Real-world scale" if m["scene"]["metric"] else "Scale is not measured", "DRIVER_DISTANCE")]
            out += [(w["message"], "ERROR") for w in m["solve"]["warnings"][:4]]
        except exchange.ManifestError as e:
            out = [(p, "ERROR") for p in e.problems[:5]]
        _diag_cache[key] = out
    return _diag_cache[key]


CLASSES = (VFXTS_Physics, VFXTS_Layer, VFXTS_State, VFXTS_OT_import_project, VFXTS_OT_import_part, VFXTS_OT_verify, VFXTS_OT_holdout, VFXTS_OT_view, VFXTS_OT_live, VFXTS_OT_place, VFXTS_OT_shadows,
           VFXTS_OT_export_again, VFXTS_OT_stop, VFXTS_OT_mark_move, VFXTS_OT_object_moves, VFXTS_OT_match_light, VFXTS_OT_physics, VFXTS_OT_no_physics,
           VFXTS_UL_layers, VFXTS_PT_main, VFXTS_PT_place, VFXTS_PT_moves, VFXTS_PT_physics, VFXTS_PT_light, VFXTS_PT_model, VFXTS_PT_parts, VFXTS_PT_occlusion, VFXTS_PT_diagnostics)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.vfxts = PointerProperty(type=VFXTS_State)
    bpy.types.Object.vfxts_physics = PointerProperty(type=VFXTS_Physics)


def unregister():
    global _job
    if _job:
        _job[0].cancel()
        _job = None
    if bpy.app.timers.is_registered(_poll):
        bpy.app.timers.unregister(_poll)
    del bpy.types.Scene.vfxts, bpy.types.Object.vfxts_physics
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
