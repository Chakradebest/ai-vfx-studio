"""Runs inside a Blender window for scripts/make_tutorial.py: takes a picture of every step, then renders the shot."""

import json
import math
import os
import sys
import traceback

import bpy
from mathutils import Vector

addon_dir, scene_dir, out = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, addon_dir)
import vfx_tracking_studio as addon  # noqa: E402
from vfx_tracking_studio import exchange, importer  # noqa: E402

addon.register()
bpy.context.preferences.view.show_splash = False
bpy.context.preferences.view.ui_scale = 0.72
places = {}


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
        bpy.ops.view3d.view_all()
        area.spaces.active.region_3d.view_perspective = "PERSP"
        area.spaces.active.region_3d.view_distance *= 0.5


def camera():
    _, area, _, _ = view()
    s = area.spaces.active
    s.region_3d.view_perspective = "CAMERA"
    s.shading.type = "MATERIAL"
    s.show_region_ui = False
    win, area, region, _ = view()
    with bpy.context.temp_override(window=win, area=area, region=region):
        bpy.ops.view3d.view_center_camera()


def thing():
    man, _ = exchange.load(scene_dir)
    sc = bpy.context.scene
    wall = importer.find(bpy.data.objects, man, "occluder:" + man["masks"][0]["id"])
    corners = [wall.matrix_world @ v.co for v in wall.data.vertices]
    cam = sc.camera.matrix_world.copy()
    back = cam.inverted()
    left, right = min(corners, key=lambda p: (back @ p).x), max(corners, key=lambda p: (back @ p).x)
    side = right - left
    side.z = 0
    away = sum(corners, Vector()) / len(corners) - cam.translation
    away.z = 0
    size = side.length * 0.24
    bpy.ops.mesh.primitive_monkey_add(size=size * 2)
    ob = bpy.context.object
    bpy.ops.object.shade_smooth()
    ob.modifiers.new("Subdivision", "SUBSURF").render_levels = 2
    mid = (left + right) / 2
    mid.z = min(c.z for c in corners) + size * 1.5
    for f, k in ((sc.frame_start, -1.05), (sc.frame_end, 1.0)):
        ob.location = mid + side * k + away.normalized() * side.length * 0.5
        ob.keyframe_insert("location", frame=f)
    ob.rotation_euler = (0, 0, (-away).to_track_quat("-Y", "Z").to_euler().z)
    m = bpy.data.materials.new("Orange")
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (1.0, 0.25, 0.04, 1)
    b.inputs["Roughness"].default_value = 0.35
    ob.data.materials.append(m)
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    sun.data.energy, sun.rotation_euler = 3.5, (0.7, 0.3, 0.4)
    sc.collection.objects.link(sun)
    sc.world = sc.world or bpy.data.worlds.new("World")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.6, 0.65, 0.7, 1)
    sc.frame_set(sc.frame_start + 22)


def save():
    with open(os.path.join(out, "places.json"), "w") as f:
        json.dump(places, f)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, "shot.blend"))


STEPS = [empty, first, panel, lambda: None, second, load, lambda: picture("3_imported"), camera, lambda: picture("4_camera"), thing, lambda: picture("5_object"), save]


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


assert math.pi
bpy.app.timers.register(run, first_interval=2.5)
