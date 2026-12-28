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
from vfx_tracking_studio import exchange, importer  # noqa: E402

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


def second():
    win, _, _, ui = view()
    places["import"] = [ui.x + ui.width * 0.45, win.height - (ui.y + ui.height - 47)]
    picture("2_panel")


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


def add():
    bpy.ops.mesh.primitive_monkey_add(size=1)
    ob = bpy.context.object
    bpy.ops.object.shade_smooth()
    ob.modifiers.new("Subdivision", "SUBSURF").render_levels = 2
    ob.data.materials.append(material("Orange", (0.8, 0.15, 0.02)))
    ob.scale = (0.85, 0.85, 0.85)
    eye, way, _ = spot(0.55, 0.2)
    ob.location = eye + way.normalized() * 3.5
    win, _, _, ui = view()
    places["place"] = [ui.x + ui.width * 0.45, win.height - (ui.y + ui.height - 159)]
    places["shadow"] = [ui.x + ui.width * 0.45, win.height - (ui.y + ui.height - 186)]
    places["model"] = [ui.x + ui.width * 0.45, win.height - (ui.y + ui.height - 240)]


def put():
    """What a click with Place on footage does. Nothing here is animated."""
    eye, way, places["spot"] = spot(0.15, 0.615)
    ob = bpy.context.object
    print("PLACED", importer.place(bpy.context, ob, eye, way), [round(v, 3) for v in ob.location])
    importer.shadow_floor(bpy.context, exchange.load(scene_dir)[0], ob)


def behind(on):
    """The frame on which the pillar hides most of the head, with and without the live masks."""
    sc = bpy.context.scene
    sc.frame_set(BEHIND)
    if not on:
        with bpy.context.temp_override(**dict(zip(("window", "area", "region"), view()[:3]))):
            bpy.ops.vfxts.live_masks()
            view()[1].spaces.active.shading.type = "MATERIAL"  # the same look, only without masks
    else:
        addon.live(bpy.context)


def finish():
    sc = bpy.context.scene
    head = bpy.context.object
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.17, segments=48, ring_count=24)
    ball = bpy.context.object
    bpy.ops.object.shade_smooth()
    ball.data.materials.append(material("Blue", (0.02, 0.16, 0.8)))
    sc.frame_set((sc.frame_start + sc.frame_end) // 2)
    eye, way, _ = spot(0.36, 0.80)
    print("PLACED", importer.place(bpy.context, ball, eye, way), [round(v, 3) for v in ball.location])
    importer.shadow_floor(bpy.context, exchange.load(scene_dir)[0], ball)
    assert head.animation_data is None and ball.animation_data is None
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy, sun.data.angle, sun.data.color, sun.rotation_euler = 4.2, 0.02, (1, 0.93, 0.82), (0.75, 0.12, 0.65)
    sc.collection.objects.link(sun)
    sc.world = sc.world or bpy.data.worlds.new("World")
    sc.world.use_nodes = True
    n = sc.world.node_tree.nodes["Background"]
    n.inputs[0].default_value, n.inputs[1].default_value = (0.5, 0.66, 0.9, 1), 0.75


def save():
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "shot.blend"))


def scene():
    win, area, region, _ = view()
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.vfxts.import_part(part="MODEL")
    bpy.context.scene.vfxts.model_mode = "MODEL"
    look(0)


def look(k):
    """Four ways to look at the reconstructed scene."""
    from mathutils import Euler, Vector
    _, area, _, _ = view()
    s = area.spaces.active
    s.shading.type, s.overlay.show_overlays = "MATERIAL", k == 0
    r = s.region_3d
    r.view_perspective = "PERSP"
    r.view_location = Vector(((0, 1.5, 0.8), (0, 1.5, 0.6), (-1.5, 1.0, 0.5), (1.5, 1.5, 0.5))[k])
    r.view_distance = (15, 13, 9, 8)[k]
    r.view_rotation = Euler(((1.05, 0, 0), (0.75, 0, 0.6), (1.2, 0, -0.75), (1.32, 0, 0.45))[k]).to_quaternion()


def notes():
    with open(os.path.join(out, "places.json"), "w") as f:
        json.dump(places, f)


STEPS = [empty, first, panel, lambda: None, second, load, lambda: picture("3_imported"), camera, lambda: picture("4_camera"), add, lambda: None,
         lambda: picture("5_added"), put, lambda: None, lambda: picture("6_placed"), lambda: behind(True), lambda: None, lambda: picture("6_behind"), lambda: behind(False), lambda: None, lambda: picture("6_nomask"),
         lambda: behind(True), finish, save, scene, lambda: None, lambda: None, lambda: picture("7_model"),
         *[f for k in (1, 2, 3) for f in (lambda k=k: look(k), lambda: None, lambda k=k: picture(f"8_model{k}"))], notes]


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
