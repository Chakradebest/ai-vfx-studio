"""Runs inside a Blender window for scripts/make_tutorial.py: takes a picture of every step, then renders the shot."""

import json
import os
import sys
import traceback

import bpy
from bpy_extras import view3d_utils

addon_dir, scene_dir, out = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, addon_dir)
import vfx_tracking_studio as addon  # noqa: E402
from vfx_tracking_studio import extras, importer, moves  # noqa: E402

addon.register()
bpy.context.preferences.view.show_splash = False
bpy.context.preferences.view.ui_scale = 0.72
places = {}
BEHIND = 60


def view():
    win = bpy.context.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
    return win, area, next(r for r in area.regions if r.type == "WINDOW"), next(r for r in area.regions if r.type == "UI")


def picture(name):
    win, area, region, _ = view()
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.screen.screenshot(filepath=os.path.join(out, name + ".png"))


def empty():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    _, area, _, _ = view()
    area.spaces.active.show_region_ui = True


def first():
    picture("1_empty")


def panel():
    win, _, _, ui = view()
    places["tab"] = [ui.x + ui.width - 10, win.height - (ui.y + ui.height - 215)]
    ui.active_panel_category = "VFX Studio"
    ui.tag_redraw()


def load():
    win, area, region, _ = view()
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.vfxts.import_project(filepath=os.path.join(scene_dir, "scene.json"))
        sc = bpy.context.scene
        sc.frame_set((sc.frame_start + sc.frame_end) // 2)
        bpy.ops.view3d.view_center_camera()


def camera():
    _, area, _, _ = view()
    s = area.spaces.active
    s.region_3d.view_perspective = "CAMERA"
    bpy.context.scene.frame_set(bpy.context.scene.frame_end)  # from here the floor behind the pillar can be seen
    win, area, region, _ = view()
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.view3d.view_center_camera()


def material(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = 0.35
    return m


def spot(x, y):
    """A place in the picture, 0 to 1 from the top left, as a ray into the scene and as a point in the window."""
    win, area, region, _ = view()
    sc = bpy.context.scene
    cam = sc.camera
    c = [cam.matrix_world @ v for v in cam.data.view_frame(scene=sc)]
    at = c[3] + (c[0] - c[3]) * x + (c[2] - c[3]) * y
    p = view3d_utils.location_3d_to_region_2d(region, area.spaces.active.region_3d, at)
    eye = cam.matrix_world.translation.copy()
    return eye, at - eye, [region.x + p.x, win.height - (region.y + p.y)]


def window():
    return bpy.context.temp_override(**dict(zip(("window", "area", "region"), view()[:3])))


def add():
    """What Add with a click does, with the monkey head."""
    global head
    sc = bpy.context.scene
    sc.vfxts.add_kind = "MONKEY"
    with window():
        head = extras.add(bpy.context, "MONKEY")
    for q in bpy.context.selected_objects:
        q.select_set(False)
    head.select_set(True)
    bpy.context.view_layer.objects.active = head
    head.modifiers.new("Subdivision", "SUBSURF").render_levels = 2
    head.data.materials.clear()
    head.data.materials.append(material("Orange", (0.8, 0.15, 0.02)))
    eye, way, _ = spot(0.55, 0.2)
    head.location = eye + way.normalized() * 3.5


def put():
    """What the click does. Nothing here is animated."""
    eye, way, places["spot"] = spot(0.15, 0.615)
    print("PLACED", importer.place(bpy.context, head, eye, way), [round(v, 3) for v in head.location])


def behind():
    """The frame on which the pillar hides most of the head."""
    bpy.context.scene.frame_set(BEHIND)


def lit():
    with window():
        print(bpy.ops.vfxts.match_light())
        bpy.context.scene.cycles.preview_samples = 64
        bpy.ops.vfxts.view(what="RENDER")


def scroll(by):
    """Move the panel up, as the mouse wheel does."""
    win, area, _, ui = view()
    with bpy.context.temp_override(window=win, area=area, region=ui):
        bpy.ops.view2d.pan(deltax=0, deltay=-by)


def ride():
    """A jelly over the moving crate, and a lamp in its way."""
    from mathutils import Vector
    sc = bpy.context.scene
    box = moves.objects(sc)[0]
    sc.frame_set(1)
    bpy.context.view_layer.update()
    top = max(c[2] for c in box.bound_box)
    m = box.matrix_world.copy()
    with window():
        bpy.ops.vfxts.view(what="FAST")
        bpy.ops.mesh.primitive_ico_sphere_add(radius=0.2, subdivisions=5, location=m @ Vector((0, 0, top + 0.5)))
        jelly = bpy.context.object
        bpy.ops.object.shade_smooth()
        jelly.name = "Jelly"
        red = material("Jelly", (0.85, 0.04, 0.1))
        red.node_tree.nodes["Principled BSDF"].inputs["Transmission Weight"].default_value = 0.85
        red.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.08
        jelly.data.materials.append(red)
        jelly.vfxts_physics.kind = "JELLY"
        sc.frame_set(80)
        a = box.matrix_world.translation.copy()
        sc.frame_set(86)
        d = (box.matrix_world.translation - a).normalized()
        p = a + d * 0.95
        brass, shade = material("Brass", (0.8, 0.6, 0.25)), material("Shade", (0.95, 0.9, 0.75))
        brass.node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 1
        parts = []
        for f, kw, z, mat in ((bpy.ops.mesh.primitive_cylinder_add, {"radius": 0.13, "depth": 0.04}, 0.02, brass), (bpy.ops.mesh.primitive_cylinder_add, {"radius": 0.018, "depth": 0.9}, 0.48, brass),
                              (bpy.ops.mesh.primitive_cone_add, {"radius1": 0.17, "radius2": 0.09, "depth": 0.24}, 0.98, shade)):
            f(location=(p.x, p.y, z), vertices=48, **kw)
            bpy.context.object.data.materials.append(mat)
            parts.append(bpy.context.object)
        for o in parts:
            o.select_set(True)
        bpy.context.view_layer.objects.active = parts[0]
        bpy.ops.object.join()
        parts[0].name = "Lamp"
        sc.frame_set(1)
        for o in bpy.context.selected_objects:
            o.select_set(False)
        jelly.select_set(True)
        bpy.context.view_layer.objects.active = jelly


def calculate():
    head.vfxts_physics.kind = "FIXED"
    with window():
        print(bpy.ops.vfxts.physics())
    bpy.context.scene.frame_set(74)
    assert head.animation_data is None


def save():
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "shot.blend"))


def look(k):
    """The reconstructed scene from outside."""
    from mathutils import Euler, Vector
    sc = bpy.context.scene
    if k == 0:
        with window():
            bpy.ops.vfxts.view(what="SCENE")
    if k == 3:
        sc.vfxts.surfaces = "OBJECT"
    _, area, _, _ = view()
    s = area.spaces.active
    s.overlay.show_overlays = False
    r = s.region_3d
    r.view_perspective = "PERSP"
    r.view_location = Vector(((0, 0.3, 0.8), (0, 0.3, 0.6), (-1.5, -1.0, 0.5), (0.5, 0, 0.5))[k])
    r.view_distance = (15, 13, 9, 13)[k]
    r.view_rotation = Euler(((1.05, 0, 0), (0.75, 0, 0.6), (1.2, 0, -0.75), (0.95, 0, 0.35))[k]).to_quaternion()


def back():
    bpy.context.scene.vfxts.surfaces = "TEXTURE"
    view()[1].spaces.active.overlay.show_overlays = True
    with window():
        bpy.ops.vfxts.view(what="FAST")


def notes():
    # Buttons of the VFX Studio tab in the pictures, for a window of 1280 x 720.
    places.update(track=[893, 132], **{"import": [893, 183]}, add=[893, 327], light=[893, 421], sun=[899, 471], render=[893, 233], mark=[885, 323], kind=[930, 436], physics=[885, 555])
    with open(os.path.join(out, "places.json"), "w") as f:
        json.dump(places, f)


def shot(name):
    return [lambda: None, lambda: picture(name)]


STEPS = [empty, first, panel, lambda: None, lambda: picture("2_panel"), load, *shot("3_imported"), camera, *shot("4_camera"), add, *shot("5_added"), put, *shot("6_placed"), behind, *shot("6_behind"),
         camera, lit, *[lambda: None] * 8, lambda: picture("7_light"), ride, lambda: scroll(330), *shot("8_ready"), calculate, *shot("8_physics"), lambda: scroll(-330), back, save,
         *[f for k in range(4) for f in (lambda k=k: look(k), lambda: None, lambda k=k: picture(f"9_model{k}"))], notes]
head = None


def run():
    try:
        STEPS.pop(0)()
    except Exception:
        traceback.print_exc()
        os._exit(3)
    if STEPS:
        return 1.2
    bpy.ops.wm.quit_blender()
    return None

bpy.app.timers.register(run, first_interval=2.5)
