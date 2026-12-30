# SPDX-License-Identifier: GPL-3.0-or-later
"""Compositing: footage, rendered CG and foreground that covers the CG.

For every mask layer the CG is hidden where   mask * (CG depth > layer distance at that pixel).
A virtual object in front of the real wall therefore stays visible, and one behind it is covered.
Optional scene depth hides the CG wherever the estimated real surface is nearer than the CG.
"""

import bpy
import numpy as np

from . import compat, exchange
from .importer import find

PREFIX = "VFXTS "


def _clear(tree):
    for n in [n for n in tree.nodes if n.name.startswith(PREFIX)]:
        tree.nodes.remove(n)


class _Builder:
    def __init__(self, tree):
        self.t = tree

    def node(self, kind, name, x, y, label=None):
        return self.adopt(compat.new_node(self.t, kind), name, x, y, label)

    def adopt(self, n, name, x, y, label=None):
        n.name = PREFIX + name
        n.label = label or name
        n.location = (x, y)
        return n

    def link(self, a, b):
        self.t.links.new(a, b)

    def value(self, name, v, x, y):
        n = self.node("CompositorNodeValue", name, x, y)
        n.outputs[0].default_value = v
        return n.outputs[0]

    def math(self, op, a, b, name, x, y, clamp=False):
        n = self.node("CompositorNodeMath", name, x, y)
        n.operation, n.use_clamp = op, clamp
        for s, v in zip(n.inputs, (a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                s.default_value = v
            else:
                self.link(v, s)
        return n.outputs[0]

    def sequence(self, image, name, man, x, y):
        t = man["timing"]
        n = self.node("CompositorNodeImage", name, x, y)
        n.image = image
        n.frame_duration = t["frame_count"]
        n.frame_start = t["frame_start"]
        n.frame_offset = t["frame_start"] - 1  # files are numbered with the scene frame
        n.use_auto_refresh = True
        return self.fit(n.outputs["Image"], name, x + 220, y)

    def fit(self, sock, name, x, y):
        s = self.adopt(compat.scale_to_render(self.t), name + " fit", x, y)
        self.link(sock, s.inputs[0])
        return s.outputs[0]


def build(scene, man, root):
    """Create or rebuild the studio's nodes. Other nodes in the tree stay as they are."""
    clip = find(bpy.data.movieclips, man, "plate")
    if clip is None:
        raise exchange.ManifestError(["Import the footage first."])
    tree = compat.compositor_tree(scene)
    _clear(tree)
    b = _Builder(tree)
    st = scene.vfxts
    scene.render.film_transparent = True
    scene.render.use_compositing = True
    bpy.context.view_layer.use_pass_z = True
    if st.match_colors:
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"

    plate = b.node("CompositorNodeMovieClip", "Footage", -900, 500)
    plate.clip = clip
    plate_out = b.fit(plate.outputs["Image"], "Footage", -680, 500)
    cg = b.node("CompositorNodeRLayers", "Rendered objects", -900, 200)
    cg.scene = scene
    z = cg.outputs["Depth"]
    # A shadow on a real surface has no distance of its own. The scene has decided already that this surface is seen, so no mask covers it.
    bare = b.math("SUBTRACT", 1.0, b.math("MULTIPLY", b.math("GREATER_THAN", z, 1e8, "No object", -640, 60), b.value("Shadows count", 0.0, -640, -60), "Shadow", -460, 60), "Not a shadow", -300, 60)
    total = None
    t = man["timing"]
    frames = np.arange(t["frame_start"], t["frame_start"] + t["frame_count"])

    def add(matte, y):
        nonlocal total
        total = matte if total is None else b.math("MAXIMUM", total, matte, "Combine %d" % y, 700, y)

    by_id = {m["id"]: m for m in man.get("masks") or []}
    y = -250
    for layer in st.layers:
        m = by_id.get(layer.layer_id)
        im = find(bpy.data.images, man, "mask:" + layer.layer_id)
        if m is None or im is None:
            continue
        nm = layer.name
        mask = b.sequence(im, "Mask " + nm, man, -900, y)
        gate = b.value(_front_name(layer), 1.0, -420, y - 60)
        if m["depth_mode"] == "distance":
            dist = np.load(exchange.safe_join(root, m["distance_file"]), allow_pickle=False)
            if len(dist) != len(frames):
                raise exchange.ManifestError(["The distance of layer %s does not match the frame range." % nm])
            zm = find(bpy.data.images, man, "maskz:" + layer.layer_id) if m.get("distance_map") else None
            vn = b.node("CompositorNodeValue", "Distance " + layer.layer_id, -420, y - 160, "Distance " + nm)
            vn.outputs[0].default_value = float(dist[0])
            compat.set_curves(tree, "VFX layer distances", 'nodes["%s"].outputs[0].default_value' % vn.name, frames, dist)
            off = b.value(_bias_name(layer), 0.0, -420, y - 260)
            away = vn.outputs[0]
            if zm is not None:  # a distance for every pixel, because large things are nearer at one end
                away = b.sequence(zm, "Distances " + nm, man, -900, y - 200)
            limit = b.math("ADD", away, b.math("ADD", off, b.value("Slack " + layer.layer_id, 0.0, -600, y - 320), "Moved " + nm, -420, y - 320), "Limit " + nm, -220, y - 200)
            behind = b.math("GREATER_THAN", z, limit, "Behind " + nm, -20, y - 160)
            behind = b.math("MULTIPLY", behind, bare, "Really behind " + nm, 70, y - 240)
            gate = b.math("MAXIMUM", gate, behind, "Gate " + nm, 160, y - 100)
        on = b.value(_on_name(layer), 1.0, 160, y - 220)
        gate = b.math("MULTIPLY", gate, on, "Enabled " + nm, 340, y - 120)
        add(b.math("MULTIPLY", mask, gate, "Cover " + nm, 520, y), y)
        y -= 420
    dim = find(bpy.data.images, man, "depth")
    if dim is not None and man.get("depth") and st.use_depth:  # nodes that are only turned off would still read a file per frame
        real = b.sequence(dim, "Scene depth", man, -900, y)
        ratio = b.math("DIVIDE", z, real, "Depth ratio", -200, y)
        # 0 where the CG is nearer, 1 where it is clearly behind. The ramp hides noise in the estimate.
        off = b.math("SUBTRACT", ratio, b.value("Depth start", 1.03, -200, y - 160), "Depth difference", 0, y)
        ramp = b.math("DIVIDE", off, b.value("Depth softness", 0.04, 0, y - 160), "Depth ramp", 180, y, clamp=True)
        add(b.math("MULTIPLY", ramp, b.value("Depth on", 0.0, 180, y - 160), "Cover depth", 380, y), y)
    image = cg.outputs["Image"]
    if total is not None:
        keep = b.math("SUBTRACT", 1.0, total, "Visible CG", 900, 0, clamp=True)
        ap = b.adopt(compat.apply_alpha(tree), "Foreground covers CG", 1080, 200)
        b.link(image, ap.inputs["Image"])
        b.link(keep, ap.inputs["Alpha"])
        image = ap.outputs["Image"]
    over, bg, fg = compat.alpha_over(tree)
    b.adopt(over, "Over footage", 1280, 400)
    b.link(plate_out, bg)
    b.link(image, fg)
    out = compat.output_socket(tree)
    out.node.location = (1500, 400)
    b.link(over.outputs[0], out)
    sync(scene)
    return tree


def _front_name(x):
    return "Front " + x.layer_id


def _on_name(x):
    return "On " + x.layer_id


def _bias_name(x):
    return "Offset " + x.layer_id


def _tree(scene):
    return scene.compositing_node_group if compat.NEW_COMPOSITOR else scene.node_tree


def exists(scene):
    tree = _tree(scene)
    return tree is not None and any(n.name.startswith(PREFIX) for n in tree.nodes)


def sync(scene):
    """Copy the panel settings into the existing nodes."""
    tree = _tree(scene)
    if tree is None:
        return

    def put(name, v):
        n = tree.nodes.get(PREFIX + name)
        if n:
            n.outputs[0].default_value = v

    st = scene.vfxts
    for x in st.layers:
        put(_front_name(x), 1.0 if x.mode == "FRONT" else 0.0)
        put(_on_name(x), 0.0 if x.mode == "OFF" else 1.0)
        put(_bias_name(x), x.bias)
        # Shadows lie on the real surface itself. Its measured shape is not exact, and must not cut holes into them.
        put("Slack " + x.layer_id, st.slack if st.model_mode == "SHADOWS" else 0.0)
    put("Shadows count", 1.0 if st.model_mode == "SHADOWS" else 0.0)
    put("Depth on", 1.0 if st.use_depth else 0.0)
    put("Depth start", 1.0 + st.depth_tolerance)
    put("Depth softness", max(1e-3, st.depth_softness))
