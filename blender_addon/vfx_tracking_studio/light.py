# SPDX-License-Identifier: GPL-3.0-or-later
"""The light of the footage for your own objects: the sun where it really stands, the sky, and the surroundings for reflections."""

import math

import bpy
from mathutils import Vector

from . import exchange, importer

SOFT = {"kind": "soft", "to_sun": [0.25, -0.35, 0.9], "sky": [0.75] * 3, "sun": [0.8] * 3, "softness": 60.0, "sure": 0.0}


def _sun(man):
    return importer.find(bpy.data.objects, man, "sun")


def apply(scene, man, root):
    """Create or update the sun and the world. Turning or dimming them by hand afterwards is fine."""
    d = man.get("light") or SOFT
    coll = importer.collection(scene, man, "root", "VFX %s" % man["project"]["name"])
    coll = importer.collection(scene, man, "light", "Light of the footage", coll)
    ob = _sun(man)
    lamp = ob.data if ob else bpy.data.lights.new("Sun of the footage", "SUN")
    ob = importer._object(man, "sun", "Sun of the footage", lamp, coll)
    to = Vector(d["to_sun"]).normalized()
    ob.rotation_mode = "XYZ"
    ob.rotation_euler = to.to_track_quat("Z", "Y").to_euler()
    ob.location = to * man["scene"]["typical_distance"] * 0.6
    top = max(max(d["sun"]), 1e-6)
    lamp.energy = top
    lamp.color = [c / top for c in d["sun"]]
    lamp.angle = math.radians(d.get("softness", 0.53))
    w = importer.find(bpy.data.worlds, man, "world")
    if w is None:
        w = importer.tag(bpy.data.worlds.new("Surroundings of the footage"), man, "world")
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    soft, seen, mix, path = (nt.nodes.new(k) for k in ("ShaderNodeBackground", "ShaderNodeBackground", "ShaderNodeMixShader", "ShaderNodeLightPath"))
    soft.inputs[0].default_value = (*[c / max(max(d["sky"]), 1e-6) for c in d["sky"]], 1)
    soft.inputs[1].default_value = max(d["sky"])
    soft.name = soft.label = "Sky light"
    seen.name = seen.label = "Reflections"
    if d.get("surroundings"):
        im = importer.find(bpy.data.images, man, "surroundings")
        path_ = exchange.safe_join(root, d["surroundings"])
        if im is None:
            im = importer.tag(bpy.data.images.load(path_, check_existing=False), man, "surroundings")
        im.filepath = path_
        im.reload()
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = im
        env.location = (-500, -200)
        nt.links.new(env.outputs[0], seen.inputs[0])
    else:
        seen.inputs[0].default_value, seen.inputs[1].default_value = soft.inputs[0].default_value, soft.inputs[1].default_value
    for n, xy in ((path, (-500, 300)), (soft, (-200, 100)), (seen, (-200, -100)), (mix, (50, 0)), (out, (250, 0))):
        n.location = xy
    nt.links.new(path.outputs["Is Diffuse Ray"], mix.inputs[0])  # diffuse light is even, only mirrors show the picture
    nt.links.new(seen.outputs[0], mix.inputs[1])
    nt.links.new(soft.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    scene.world = w
    return d


def lamps(scene, man):
    """Lamps that are not from the footage."""
    sun = _sun(man)
    return [o for o in scene.objects if o.type == "LIGHT" and o is not sun and not o.hide_render]


def cycles(scene):
    """Render with Cycles, on the graphics card when Blender can use one."""
    scene.render.engine = "CYCLES"
    c = scene.cycles
    c.use_denoising = True
    if c.samples > 256 or c.samples == 4096:
        c.samples = 96
    if c.preview_samples > 64:
        c.preview_samples = 24
    c.use_preview_denoising = True
    try:
        p = bpy.context.preferences.addons["cycles"].preferences
        if p.compute_device_type == "NONE":
            for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
                try:
                    p.compute_device_type = kind
                    p.get_devices()
                except TypeError:
                    continue
                if any(d.type == kind for d in p.devices):
                    for d in p.devices:
                        d.use = d.type == kind
                    break
                p.compute_device_type = "NONE"
        if p.compute_device_type != "NONE":
            c.device = "GPU"
    except (KeyError, AttributeError):
        pass
