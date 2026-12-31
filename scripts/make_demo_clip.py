"""Render the clip that the tutorial tracks: a walk through a courtyard with floor tiles, so any slip would be easy to see.

One crate stands still, then slides and turns, then stands still again. Where it really is on every frame is written to truth.json,
together with the direction of the sun, so that the tests can measure how well the studio finds both.

    blender -b --factory-startup --python scripts/make_demo_clip.py -- <folder for pictures> [walker] [test frame]

With "walker" somebody walks through the courtyard instead of the crate.
"""

import json
import math
import os
import random
import sys

import bpy
from mathutils import Euler, Vector

args = sys.argv[sys.argv.index("--") + 1:]
WALKER = "walker" in args
args = [a for a in args if a != "walker"]
FRAMES = 120 if WALKER else 144
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
random.seed(5)


def material(name, build):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Roughness"].default_value = 0.8
    build(nt, b, nt.links.new)
    return m


def coords(nt, scale=1.0):
    c, mp = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (scale,) * 3
    nt.links.new(c.outputs["Object"], mp.inputs["Vector"])
    return mp.outputs[0]


def noise(nt, vec, scale, detail=8):
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = scale, detail
    nt.links.new(vec, n.inputs["Vector"])
    return n.outputs["Fac"]


def ramp(nt, fac, *stops):
    r = nt.nodes.new("ShaderNodeValToRGB")
    r.color_ramp.elements[0].position, r.color_ramp.elements[0].color = stops[0][0], (*stops[0][1], 1)
    r.color_ramp.elements[1].position, r.color_ramp.elements[1].color = stops[-1][0], (*stops[-1][1], 1)
    for at, col in stops[1:-1]:
        r.color_ramp.elements.new(at).color = (*col, 1)
    nt.links.new(fac, r.inputs[0])
    return r.outputs["Color"]


def multiply(nt, a, b, k=1.0):
    m = nt.nodes.new("ShaderNodeMix")
    m.data_type, m.blend_type = "RGBA", "MULTIPLY"
    m.inputs["Factor"].default_value = k
    nt.links.new(a, m.inputs[6])
    nt.links.new(b, m.inputs[7])
    return m.outputs[2]


def bricks(c1, c2, mortar, width, height, gap, squash=1.0, offset=0.5, turn=(0, 0, 0)):
    def build(nt, b, link):
        vec = coords(nt)
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Rotation"].default_value = turn
        link(vec, mp.inputs["Vector"])
        t = nt.nodes.new("ShaderNodeTexBrick")
        t.offset, t.squash = offset, squash
        for k, v in (("Color1", c1), ("Color2", c2), ("Mortar", mortar)):
            t.inputs[k].default_value = (*v, 1)
        t.inputs["Scale"].default_value = 1
        t.inputs["Brick Width"].default_value, t.inputs["Row Height"].default_value, t.inputs["Mortar Size"].default_value = width, height, gap
        link(mp.outputs[0], t.inputs["Vector"])
        dirt = ramp(nt, noise(nt, vec, 1.7), (0.3, (0.5, 0.48, 0.45)), (0.65, (1, 1, 1)))
        fine = ramp(nt, noise(nt, vec, 38), (0.3, (0.62, 0.62, 0.62)), (0.7, (1, 1, 1)))
        link(multiply(nt, multiply(nt, t.outputs["Color"], dirt), fine), b.inputs["Base Color"])
        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value, bump.invert = 0.5, 0.02, True
        link(t.outputs["Fac"], bump.inputs["Height"])
        link(bump.outputs[0], b.inputs["Normal"])
    return build


def wood(nt, b, link):
    vec = coords(nt)
    w = nt.nodes.new("ShaderNodeTexWave")
    w.inputs["Scale"].default_value, w.inputs["Distortion"].default_value, w.inputs["Detail"].default_value = 3.2, 5, 4
    link(vec, w.inputs["Vector"])
    a = ramp(nt, w.outputs["Fac"], (0.1, (0.16, 0.08, 0.035)), (0.9, (0.46, 0.27, 0.13)))
    link(multiply(nt, a, ramp(nt, noise(nt, vec, 14), (0.3, (0.55, 0.55, 0.55)), (0.7, (1, 1, 1)))), b.inputs["Base Color"])


def plaster(col):
    def build(nt, b, link):
        vec = coords(nt)
        a = ramp(nt, noise(nt, vec, 1.3), (0.3, tuple(0.62 * c for c in col)), (0.7, col))
        link(multiply(nt, a, ramp(nt, noise(nt, vec, 22), (0.32, (0.55, 0.55, 0.55)), (0.68, (1, 1, 1)))), b.inputs["Base Color"])
    return build


def leaves(nt, b, link):
    link(ramp(nt, noise(nt, coords(nt), 6), (0.3, (0.02, 0.07, 0.015)), (0.7, (0.12, 0.28, 0.05))), b.inputs["Base Color"])


def box(name, at, size, mat, turn=0.0, bevel=0.012):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(at[0], at[1], at[2] + size[2] / 2), rotation=(0, 0, turn))
    o = bpy.context.object
    o.name, o.scale = name, size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel:
        o.modifiers.new("Bevel", "BEVEL").width = bevel
    o.data.materials.append(mat)
    return o


tiles = material("Tiles", bricks((0.42, 0.40, 0.37), (0.30, 0.29, 0.28), (0.10, 0.095, 0.09), 0.6, 0.6, 0.012, offset=0.0))
upright = (math.pi / 2, 0, 0)
brick = material("Brick", bricks((0.44, 0.13, 0.075), (0.28, 0.075, 0.045), (0.36, 0.33, 0.30), 0.25, 0.085, 0.009, turn=upright))
cream, blue, oak, green = material("Plaster", plaster((0.62, 0.52, 0.38))), material("Door", plaster((0.05, 0.16, 0.27))), material("Wood", wood), material("Leaves", leaves)
clay, metal = material("Clay", plaster((0.52, 0.2, 0.1))), material("Frame", plaster((0.75, 0.74, 0.7)))
glass = material("Window", lambda nt, b, link: (setattr(b.inputs["Base Color"], "default_value", (0.03, 0.05, 0.07, 1)), setattr(b.inputs["Roughness"], "default_value", 0.12)))

box("Floor", (0, 2, -0.1), (22, 18, 0.1), tiles, bevel=0)
box("Back wall", (0, 8.2, 0), (22, 0.3, 4.6), cream)
box("Low bricks", (0, 8.0, 0), (22, 0.16, 0.75), brick)
box("Left wall", (-7.6, 3, 0), (0.3, 11, 4.2), cream)
box("Pillar", (0.15, 2.55, 0), (0.85, 0.5, 3.4), brick)
box("Pillar foot", (0.15, 2.55, 0), (1.05, 0.7, 0.22), metal)
for x in (-5.2, -1.7, 4.9):
    box("Window frame", (x, 8.02, 1.35), (1.35, 0.14, 1.7), metal)
    for dx in (-0.31, 0.31):
        box("Pane", (x + dx, 7.96, 1.45), (0.54, 0.06, 1.5), glass, bevel=0)
box("Door frame", (2.0, 8.0, 0), (1.3, 0.2, 2.5), metal)
box("Door", (2.0, 7.92, 0), (1.05, 0.1, 2.35), blue)
for at, s, turn in (((-3.6, 5.6, 0), 0.9, 0.2), ((-2.75, 6.1, 0), 0.7, -0.35), ((-3.5, 5.7, 0.9), 0.6, 0.55), ((3.9, 5.2, 0), 0.8, 0.4)):
    box("Crate", at, (s, s, s), oak, turn, 0.02)
for x, y in ((-6.3, 6.9), (0.5, 7.2), (3.4, 7.3), (6.2, 6.6), (-5.0, 3.6)):
    bpy.ops.mesh.primitive_cone_add(radius1=0.24, radius2=0.36, depth=0.55, location=(x, y, 0.275), vertices=40)
    bpy.context.object.data.materials.append(clay)
    for _ in range(46):
        a, up = random.uniform(0, 6.28), random.uniform(0.2, 1.3)
        bpy.ops.mesh.primitive_plane_add(size=1, location=(x, y, 0.55))
        o = bpy.context.object
        o.scale = (0.035, 0.36 + 0.2 * random.random(), 1)
        o.rotation_euler = Euler((up, 0, a))
        o.location = Vector((x, y, 0.62)) + o.rotation_euler.to_matrix() @ Vector((0, 0.3, 0))
        o.data.materials.append(green)
box("Bench seat", (5.4, 3.6, 0.42), (1.7, 0.42, 0.07), oak, -0.5)
for k in (-0.65, 0.65):
    box("Bench leg", (5.4 + k * math.cos(0.5), 3.6 - k * math.sin(0.5), 0), (0.1, 0.36, 0.42), metal, -0.5)

mover = box("Moving crate", (0, 0, -0.3), (0.95, 0.65, 0.6), oak, 0, 0.015)  # its middle is its origin
for k in (-0.3, 0.3):
    strap = box("Strap", (k, 0, -0.306), (0.06, 0.665, 0.612), blue, 0, 0.004)
    strap.parent = mover

if WALKER:
    mover.location.z = -50
    shirt, trousers, skin = material("Shirt", plaster((0.75, 0.12, 0.08))), material("Trousers", plaster((0.05, 0.07, 0.16))), material("Skin", plaster((0.72, 0.45, 0.33)))
    walker = bpy.data.objects.new("Walker", None)
    sc.collection.objects.link(walker)

    def limb(name, a, b, r, mat, parent):
        a, b = Vector(a), Vector(b)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=1, segments=24, ring_count=16, location=(0, 0, 0))
        o = bpy.context.object
        for v in o.data.vertices:  # a capsule from a to b, with its origin in a
            z = v.co.z
            v.co = Vector((v.co.x * r, v.co.y * r, z * r + ((b - a).length if z < 0 else 0) * -1))
        o.name, o.location, o.parent = name, a, parent
        o.data.materials.append(mat)
        bpy.ops.object.shade_smooth()
        return o

    limb("Body", (0, 0, 1.36), (0, 0, 0.98), 0.17, shirt, walker)
    limb("Head", (0, 0, 1.66), (0, 0, 1.62), 0.11, skin, walker)
    legs = [limb("Leg", (0, y, 0.92), (0, y, 0.085), 0.085, trousers, walker) for y in (-0.1, 0.1)]
    arms = [limb("Arm", (0, y, 1.36), (0, y, 0.82), 0.052, shirt, walker) for y in (-0.23, 0.23)]

sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
sun.data.energy, sun.data.angle, sun.data.color, sun.rotation_euler = 4.2, 0.02, (1, 0.93, 0.82), (0.75, 0.12, 0.65)
sc.collection.objects.link(sun)
sc.world = bpy.data.worlds.new("Sky")
sc.world.use_nodes = True
bg = next(n for n in sc.world.node_tree.nodes if n.type == "BACKGROUND")
bg.inputs[0].default_value, bg.inputs[1].default_value = (0.5, 0.66, 0.9, 1), 0.75

cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
cam.data.lens, cam.data.sensor_width = 27, 36
sc.collection.objects.link(cam)
sc.camera = cam
for f in range(1, FRAMES + 1):  # a person walking sideways: steps, small turns and breathing
    s = (f - 1) / (FRAMES - 1)
    t = f / 24
    cam.location = (-2.1 + 4.4 * s, -2.6 + 0.5 * math.sin(2.2 * s), 1.62 + 0.022 * math.sin(2 * math.pi * 1.7 * t) + 0.01 * math.sin(5.1 * t))
    cam.rotation_euler = (math.radians(83.5) + 0.010 * math.sin(3.1 * t) + 0.004 * math.sin(9.7 * t), 0.007 * math.sin(2.3 * t + 1),
                          0.20 - 0.40 * s + 0.012 * math.sin(2.7 * t) + 0.004 * math.sin(8.3 * t))
    g = min(1.0, max(0.0, (f - 36) / 84))
    g = g * g * (3 - 2 * g)
    if not WALKER:
        mover.location = (-2.5 + 4.7 * g, 2.4 - 0.9 * math.sin(math.pi * g) - 0.3 * g, 0.306)
    mover.rotation_euler = (0, 0, 0.35 - 1.5 * g)
    mover.keyframe_insert("location", frame=f)
    mover.keyframe_insert("rotation_euler", frame=f)
    if WALKER:
        walker.location = (3.4 - 5.2 * s, 1.0 + 0.5 * math.sin(3 * s), 0)
        walker.rotation_euler = (0, 0, math.pi)
        walker.keyframe_insert("location", frame=f)
        walker.keyframe_insert("rotation_euler", frame=f)
        a = 0.45 * math.sin(2 * math.pi * 0.95 * t)
        for o, k in ((legs[0], 1), (legs[1], -1), (arms[0], -0.8), (arms[1], 0.8)):
            o.rotation_euler = (0, k * a, 0)
            o.keyframe_insert("rotation_euler", frame=f)
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_euler", frame=f)

r = sc.render
sc.frame_start, sc.frame_end = 1, FRAMES
r.fps, r.resolution_x, r.resolution_y = 24, 1280, 720
r.engine = "CYCLES"
r.use_motion_blur, r.motion_blur_shutter = True, 0.25
sc.cycles.samples, sc.cycles.use_denoising = 48, True
sc.view_settings.view_transform = "Standard"
p = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA", "HIP", "METAL"):
    try:
        p.compute_device_type = kind
        p.get_devices()
        if any(d.type == kind for d in p.devices):
            for d in p.devices:
                d.use = d.type == kind
            sc.cycles.device = "GPU"
            break
    except TypeError:
        continue
r.image_settings.file_format = "PNG"
truth = {"frames": [], "box": [], "camera": [], "box_size": [0.95, 0.65, 0.6]}
for f in range(1, FRAMES + 1):
    sc.frame_set(f)
    truth["frames"].append(f)
    truth["box"].append([list(q) for q in (walker if WALKER else mover).matrix_world])
    truth["camera"].append([list(q) for q in cam.matrix_world])
truth["to_sun"] = list(sun.matrix_world.to_3x3() @ Vector((0, 0, 1)))
os.makedirs(args[0], exist_ok=True)
with open(os.path.join(args[0], "truth.json"), "w") as out:
    json.dump(truth, out)
if len(args) > 1:
    for f in args[1:]:
        sc.frame_set(int(f))
        r.filepath = os.path.join(args[0], "test_%04d.png" % int(f))
        bpy.ops.render.render(write_still=True)
else:
    r.filepath = os.path.join(args[0], "f_")
    bpy.ops.render.render(animation=True)
