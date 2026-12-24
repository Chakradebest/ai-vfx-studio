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
from bpy_extras.io_utils import ImportHelper

from . import compositor, exchange, importer


def _sync(self, context):
    compositor.sync(self.id_data)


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
    use_depth: BoolProperty(name="Use estimated depth", update=_sync,
                            description="Also hide 3D objects behind surfaces found by AI depth. Approximate")
    depth_tolerance: FloatProperty(name="Tolerance", default=0.03, min=0, soft_max=0.3, subtype="FACTOR", update=_sync,
                                   description="How much farther than the real surface an object must be before it is hidden")
    depth_softness: FloatProperty(name="Softness", default=0.04, min=0.001, soft_max=0.3, subtype="FACTOR", update=_sync)
    match_colors: BoolProperty(name="Keep footage colors", default=True,
                               description="Sets the view transform to Standard so the footage looks as it was filmed")
    summary: StringProperty()
    verified: StringProperty()


def _load(op, context):
    try:
        return exchange.load(bpy.path.abspath(context.scene.vfxts.path))
    except exchange.ManifestError as e:
        op.report({"ERROR"}, "This scene cannot be used: " + "; ".join(e.problems[:3]))
    return None, None


def run_import(scene, man, root, what):
    """what is a set of CAMERA, FOOTAGE, POINTS, MASKS, DEPTH, OCCLUDERS, COMPOSITE."""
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
    if "COMPOSITE" in what and man.get("plate"):
        compositor.build(scene, man, root)
        done.append("compositing")
    scene.vfxts.summary = man["project"]["name"]
    return done


ALL = {"CAMERA", "FOOTAGE", "POINTS", "MASKS", "DEPTH", "OCCLUDERS", "COMPOSITE"}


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
        self.report({"INFO"}, "Imported " + ", ".join(done))
        return {"FINISHED"}


class VFXTS_OT_import_part(bpy.types.Operator):
    """Import or refresh one part of the project"""
    bl_idname = "vfxts.import_part"
    bl_label = "Import part"
    bl_options = {"REGISTER", "UNDO"}
    part: EnumProperty(items=[(k, k.title(), "") for k in sorted(ALL)] + [("ALL", "All", "")])

    @classmethod
    def poll(cls, context):
        return bool(context.scene.vfxts.path)

    @classmethod
    def description(cls, context, p):
        return {"ALL": "Read the export again and update everything. Your own objects stay as they are",
                "COMPOSITE": "Create nodes that put rendered objects into the footage, behind the masked foreground",
                }.get(p.part, "Import or refresh this part of the project")

    def execute(self, context):
        man, root = _load(self, context)
        if man is None:
            return {"CANCELLED"}
        try:
            done = run_import(context.scene, man, root, ALL if self.part == "ALL" else {self.part})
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
            o.hide_render = False
            o.display_type = "WIRE"
        self.report({"INFO"}, "%d object%s now hide what is behind them" % (len(obs), "" if len(obs) == 1 else "s"))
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
        col.operator("vfxts.import_part", icon="FILE_REFRESH", text="Update imported assets").part = "ALL"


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
        g = self.layout.grid_flow(columns=2, align=True, even_columns=True)
        for part, text, icon in (("CAMERA", "Solved camera", "CAMERA_DATA"), ("POINTS", "Point cloud", "OUTLINER_OB_POINTCLOUD"),
                                 ("FOOTAGE", "Footage", "SEQUENCE"), ("MASKS", "Masks", "MOD_MASK"),
                                 ("DEPTH", "Depth maps", "TEXTURE"), ("OCCLUDERS", "Occluders", "MESH_PLANE")):
            g.operator("vfxts.import_part", text=text, icon=icon).part = part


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


CLASSES = (VFXTS_Layer, VFXTS_State, VFXTS_OT_import_project, VFXTS_OT_import_part, VFXTS_OT_verify, VFXTS_OT_holdout,
           VFXTS_UL_layers, VFXTS_PT_main, VFXTS_PT_parts, VFXTS_PT_occlusion, VFXTS_PT_diagnostics)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.vfxts = PointerProperty(type=VFXTS_State)


def unregister():
    del bpy.types.Scene.vfxts
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
