# SPDX-License-Identifier: GPL-3.0-or-later
"""The few places where Blender 4.2 and 5.x differ."""

import bpy
import numpy as np

NEW_COMPOSITOR = bpy.app.version >= (5, 0, 0)

_NODES_5 = {
    "CompositorNodeMath": "ShaderNodeMath",
    "CompositorNodeValue": "ShaderNodeValue",
    "CompositorNodeMapRange": "ShaderNodeMapRange",
}


def compositor_tree(scene):
    """The scene's compositing tree, created when missing. An existing tree is never replaced."""
    if NEW_COMPOSITOR:
        tree = scene.compositing_node_group
        if tree is None:
            tree = bpy.data.node_groups.new("VFX Compositing", "CompositorNodeTree")
            scene.compositing_node_group = tree
        return tree
    if not scene.use_nodes:
        scene.use_nodes = True
        # Blender fills a new tree with a default pair of nodes that would compete with ours.
        for n in list(scene.node_tree.nodes):
            scene.node_tree.nodes.remove(n)
    return scene.node_tree


def new_node(tree, kind):
    return tree.nodes.new(_NODES_5.get(kind, kind) if NEW_COMPOSITOR else kind)


def output_socket(tree):
    """Input socket that receives the final image."""
    if not NEW_COMPOSITOR:
        node = next((n for n in tree.nodes if n.bl_idname == "CompositorNodeComposite"), None)
        return (node or tree.nodes.new("CompositorNodeComposite")).inputs[0]
    outs = [s for s in tree.interface.items_tree if s.item_type == "SOCKET" and s.in_out == "OUTPUT"]
    if not outs:
        tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    node = next((n for n in tree.nodes if n.bl_idname == "NodeGroupOutput"), None) or tree.nodes.new("NodeGroupOutput")
    return node.inputs[0]


def alpha_over(tree):
    """Returns node, background socket, foreground socket."""
    n = tree.nodes.new("CompositorNodeAlphaOver")
    if NEW_COMPOSITOR:
        return n, n.inputs["Background"], n.inputs["Foreground"]
    return n, n.inputs[1], n.inputs[2]


def apply_alpha(tree):
    """Node that multiplies a premultiplied image by a matte."""
    n = tree.nodes.new("CompositorNodeSetAlpha")
    if NEW_COMPOSITOR:
        n.inputs["Type"].default_value = "Apply Mask"
    else:
        n.mode = "APPLY"
    return n


def scale_to_render(tree):
    n = tree.nodes.new("CompositorNodeScale")
    if NEW_COMPOSITOR:
        n.inputs["Type"].default_value = "Render Size"
    else:
        n.space = "RENDER_SIZE"
    return n


def _fcurves(owner, action):
    if hasattr(action, "layers") and hasattr(action, "slots"):  # layered actions, 4.4 and later
        ad = owner.animation_data
        slot = ad.action_slot
        if slot is None:
            slot = action.slots[0] if len(action.slots) else action.slots.new(owner.id_type, owner.name)
            ad.action_slot = slot
        layer = action.layers[0] if len(action.layers) else action.layers.new("Layer")
        strip = layer.strips[0] if len(layer.strips) else layer.strips.new(type="KEYFRAME")
        return strip.channelbag(slot, ensure=True).fcurves
    return action.fcurves


def set_curves(owner, name, path, frames, values):
    """Replace the keyframes of a property. values has shape (frames,) or (frames, channels)."""
    values = np.asarray(values, dtype=np.float64)
    single = values.ndim == 1
    values = values.reshape(len(frames), -1)
    ad = owner.animation_data or owner.animation_data_create()
    if ad.action is None:
        ad.action = bpy.data.actions.new(name)
    curves = _fcurves(owner, ad.action)
    for i in range(values.shape[1]):
        idx = 0 if single else i
        old = curves.find(path, index=idx)
        if old:
            curves.remove(old)
        c = curves.new(path, index=idx)
        n = len(frames)
        c.keyframe_points.add(n)
        co = np.empty(n * 2, dtype=np.float32)
        co[0::2], co[1::2] = frames, values[:, i]
        c.keyframe_points.foreach_set("co", co)
        c.keyframe_points.foreach_set("interpolation", np.ones(n, dtype=np.int32))  # 1 is linear
        c.update()
