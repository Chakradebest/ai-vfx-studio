"""Convert the segmentation models to ONNX for the app. Needed only when a model is added or changed; users download the results.

uv run --extra models python scripts/export_models.py <model folder or Hugging Face id> <out folder> [--parts ...]

The video model becomes three graphs that exchange plain tensors, so that they can stay on the GPU between frames:
  encode   uint8 picture -> features
  prompt   features + clicks -> masks
  start    features + approved mask -> memory
  step     features + memories of earlier frames -> mask + new memory
Every graph has fixed sizes. Unused memory places are switched off by a mask, so the GPU compiles each graph only once.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

SLOTS, POINTERS = 7, 16
_mask: list = [None]


def attention(module, query, key, value, attention_mask=None, scaling=None, dropout=0.0, **kw):
    w = torch.matmul(query, key.transpose(-1, -2)) * scaling
    m = _mask[0]
    if m is not None and key.shape[-2] == m.shape[-1]:
        w = w + m
    return torch.matmul(torch.softmax(w, -1), value).transpose(1, 2), None


ALL_ATTENTION_FUNCTIONS.register("switched", attention)


def load(src: str):
    c = AutoConfig.from_pretrained(src)
    if "edgetam" in c.model_type:
        from transformers import EdgeTamVideoModel as Model
    else:
        from transformers import Sam2VideoModel as Model
    m = Model.from_pretrained(src, attn_implementation="switched").eval()
    for x in m.modules():
        if hasattr(x, "config") and hasattr(x.config, "_attn_implementation"):
            x.config._attn_implementation = "switched"
    return m, "edgetam" in c.model_type


class Encode(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.mean = nn.Buffer(torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.std = nn.Buffer(torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)

    def forward(self, picture):
        x = (picture.permute(0, 3, 1, 2).to(self.m.dtype) - self.mean.to(self.m.dtype)) / self.std.to(self.m.dtype)
        f = self.m.get_image_features(x, return_dict=True).fpn_hidden_states
        n = picture.shape[0]
        return tuple(a.permute(1, 2, 0).reshape(n, a.shape[-1], *s) for a, s in zip(f, self.m.backbone_feature_sizes))


class Prompt(nn.Module):
    """All four masks for the clicks of one object, or for many single clicks at once."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, high0, high1, low, points, labels):
        m = self.m
        n = points.shape[0]
        low = low + m.no_memory_embedding.reshape(1, -1, 1, 1)
        pe = m.get_image_wide_positional_embeddings()
        s, d = m.prompt_encoder(input_points=points[None], input_labels=labels[None], input_boxes=None, input_masks=None)
        dec = m.mask_decoder
        was = dec.dynamic_multimask_via_stability
        dec.dynamic_multimask_via_stability = False
        a = dec(image_embeddings=low, image_positional_embeddings=pe, sparse_prompt_embeddings=s, dense_prompt_embeddings=d, multimask_output=True,
                high_resolution_features=[high0, high1])
        b = dec(image_embeddings=low, image_positional_embeddings=pe, sparse_prompt_embeddings=s, dense_prompt_embeddings=d, multimask_output=False,
                high_resolution_features=[high0, high1])
        dec.dynamic_multimask_via_stability = was
        return torch.cat([b[0][0], a[0][0]], 1).reshape(n, 4, 256, 256).float(), torch.cat([b[1][0], a[1][0]], 1).reshape(n, 4).float()


class Memory(nn.Module):
    def __init__(self, m, edge):
        super().__init__()
        self.m, self.edge = m, edge

    def remember(self, low, high, score, given):
        """Memory of a frame as (tokens, 64) and its place encoding."""
        f = low.flatten(2).permute(2, 0, 1)
        a, b = self.m._encode_new_memory(f, high, score, given)
        d = self.m.dtype
        return a.to(d).reshape(-1, 64), b.to(d).reshape(-1, 64)


class Start(Memory):
    def forward(self, high0, high1, low, mask):
        o = self.m._use_mask_as_output(low, [high0, high1], mask)
        mem, pos = self.remember(low, o.high_res_masks, o.object_score_logits.reshape(1, 1), False)
        return mem, pos, o.object_pointer.reshape(1, 256)


class Step(Memory):
    def forward(self, high0, high1, low, age, age_on, pointer_age, pointer_on, *bank):
        """age is the distance of each memory in steps, 0 for an approved frame. bank holds SLOTS memories, SLOTS encodings, POINTERS pointers."""
        m, d = self.m, self.m.dtype
        mems, poss, ptrs = bank[:SLOTS], bank[SLOTS:2 * SLOTS], bank[2 * SLOTS:]
        per = mems[0].shape[0]
        t = m.memory_temporal_positional_encoding.reshape(-1, 64)
        t = torch.cat([t[-1:], t[:-1]])  # age 0 uses the last entry
        tp = t[age]
        memory = torch.cat(mems)
        place = torch.cat([p + tp[i:i + 1] for i, p in enumerate(poss)])
        from transformers.models.sam2_video.modeling_sam2_video import get_1d_sine_pe
        pt = torch.cat(ptrs)
        if m.config.enable_temporal_pos_encoding_for_object_pointers:
            pp = m.temporal_positional_encoding_projection_layer(get_1d_sine_pe(pointer_age / (POINTERS - 1), dim=256).to(d))
        else:
            pp = torch.zeros(POINTERS, 64, dtype=d)
        memory = torch.cat([memory, pt.reshape(-1, 64)])[:, None]
        place = torch.cat([place, pp.repeat_interleave(4, 0)])[:, None]
        on = torch.cat([age_on.repeat_interleave(per), pointer_on.repeat_interleave(4)])
        _mask[0] = ((1 - on) * -1e4).reshape(1, 1, 1, -1).to(d)
        f = low.flatten(2).permute(2, 0, 1)
        pe = m.vision_encoder.neck.position_encoding(torch.Size((1, 256, 64, 64)), low.device, d).flatten(2).permute(2, 0, 1).to(d)
        kw = {"num_spatial_memory_tokens": SLOTS} if self.edge else {}
        c = m.memory_attention(current_vision_features=f, current_vision_position_embeddings=pe, memory=memory, memory_posision_embeddings=place,
                               num_object_pointer_tokens=POINTERS * 4, **kw)
        _mask[0] = None
        c = c.squeeze(1).transpose(1, 2).reshape(1, 256, 64, 64)
        o = m._single_frame_forward(image_embeddings=[high0, high1, c], multimask_output=True)
        mem, pos = self.remember(low, o.high_res_masks, o.object_score_logits.reshape(1, 1), False)
        return o.pred_masks.reshape(256, 256).float(), o.object_score_logits.reshape(1).float(), mem, pos, o.object_pointer.reshape(1, 256)


# --- naming what is in a picture --------------------------------------------
class Pool(nn.Module):
    """Adaptive average pooling for one known size, written as two multiplications because ONNX has no adaptive pooling."""

    def __init__(self, out: int, h: int, w: int):
        super().__init__()
        self.a, self.b = (nn.Buffer(self._weights(out, n)) for n in (h, w))

    @staticmethod
    def _weights(out: int, n: int):
        m = torch.zeros(out, n)
        for i in range(out):
            a, b = i * n // out, -(-(i + 1) * n // out)
            m[i, a:b] = 1 / (b - a)
        return m

    def forward(self, x):
        return self.a @ x @ self.b.T


class Kinds(nn.Module):
    """Probability of 150 kinds of things at a quarter of the picture size."""

    def __init__(self, src: str, h: int, w: int):
        super().__init__()
        from transformers import UperNetForSemanticSegmentation
        self.m = UperNetForSemanticSegmentation.from_pretrained(src).eval()
        for x in list(self.m.decode_head.modules()):
            if isinstance(getattr(x, "layers", None), list):  # this block keeps its parts in a plain list
                x.layers = [Pool(c.output_size, h // 32, w // 32) if isinstance(c, nn.AdaptiveAvgPool2d) else c for c in x.layers]
        self.mean = nn.Buffer(torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1))
        self.std = nn.Buffer(torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1))

    def forward(self, picture):
        x = (picture.permute(0, 3, 1, 2).float() - self.mean) / self.std
        return self.m.decode_head(self.m.backbone.forward_with_filtered_kwargs(x).feature_maps).softmax(1)


def kinds(src: str, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    net = Kinds(src, 512, 896)
    with torch.inference_mode():
        torch.onnx.export(net, (torch.zeros(1, 512, 896, 3, dtype=torch.uint8),), str(out / "kinds.onnx"), input_names=["picture"], output_names=["kinds"], opset_version=17, dynamo=False)
    (out / "graph.json").write_text(json.dumps({"width": 896, "height": 512, "names": [net.m.config.id2label[i] for i in range(150)]}))


# --- distances from several views --------------------------------------------
class Match(nn.Module):
    """Plane sweep: tries many distances for every pixel and says how alike the surroundings are in one other view.

    It has no trained weights. As a graph it runs on every graphics card the AI models run on.
    near is the reciprocal distance in the middle of the search, reach half its width.
    """

    def __init__(self, tries: int):
        super().__init__()
        self.tries = tries
        self.at = nn.Buffer(torch.linspace(-1, 1, tries).view(-1, 1, 1))

    @staticmethod
    def pool(x):
        return F.avg_pool2d(x, 7, 1, 3, count_include_pad=False)

    def forward(self, picture, other, turn, shift, near, reach):
        h, w = picture.shape[-2:]
        y, x = torch.meshgrid(torch.arange(h).float() + 0.5, torch.arange(w).float() + 0.5, indexing="ij")
        p = torch.stack([x, y, torch.ones_like(x)]).reshape(3, -1)
        inv = near + self.at * reach  # (tries, H, W)
        a = (turn @ p).reshape(3, h, w)
        z = (a[2] + shift[2] * inv).clamp_min(1e-6)
        gx = (a[0] + shift[0] * inv) / z / w * 2 - 1
        gy = (a[1] + shift[1] * inv) / z / h * 2 - 1
        q = F.grid_sample(other.expand(self.tries, 1, h, w), torch.stack([gx, gy], -1), mode="bilinear", padding_mode="zeros", align_corners=False)
        m = self.pool(picture)
        v = self.pool(picture * picture) - m * m
        m2 = self.pool(q)
        v2 = self.pool(q * q) - m2 * m2
        n = (self.pool(picture * q) - m * m2) / torch.sqrt((v * v2).clamp_min(1e-9)) * (v / (v + 2e-5))  # flat areas prove nothing
        inside = ((gx.abs() < 0.98) & (gy.abs() < 0.98)).float()
        return n[:, 0] * inside - (1 - inside)


class Pick(nn.Module):
    """The distance that fits best. guide is an expected reciprocal distance, trust how much it counts where the picture has no structure."""

    def __init__(self, tries: int):
        super().__init__()
        self.tries = tries
        self.at = nn.Buffer(torch.linspace(-1, 1, tries).view(-1, 1, 1))

    def forward(self, c0, c1, c2, c3, near, reach, guide, trust):
        a, b, c, d = torch.maximum(c0, c1), torch.minimum(c0, c1), torch.maximum(c2, c3), torch.minimum(c2, c3)
        c = (torch.maximum(a, c) + torch.maximum(torch.minimum(a, c), torch.maximum(b, d))) / 2  # hidden in some views is normal, so the two best count
        inv = near + self.at * reach
        e = c + trust * torch.exp(-(((inv - guide) / (0.08 * guide + 1e-9)) ** 2))
        i = e.argmax(0, keepdim=True)
        lo, hi = (i - 1).clamp_min(0), (i + 1).clamp_max(self.tries - 1)
        e0, e1, e2 = (torch.gather(e, 0, j) for j in (lo, i, hi))
        d = (0.5 * (e0 - e2) / (e0 - 2 * e1 + e2).clamp_max(-1e-6)).clamp(-0.5, 0.5)
        found = near + (self.at[0] + (i.float() + d) * 2 / (self.tries - 1)) * reach
        return found[0], torch.gather(c, 0, i)[0]


def sweep(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for tries, h, w in ((64, 288, 512), (16, 576, 1024)):
        x, one, c = torch.rand(1, 1, h, w), torch.ones(1, h, w), torch.rand(tries, h, w)
        with torch.inference_mode():
            torch.onnx.export(Match(tries), (x, x, torch.eye(3), torch.rand(3), one, one * 0.5), str(out / f"match{tries}.onnx"),
                              input_names=["picture", "other", "turn", "shift", "near", "reach"], output_names=["alike"], opset_version=17, dynamo=False)
            torch.onnx.export(Pick(tries), (c, c, c, c, one, one * 0.5, one, one * 0), str(out / f"pick{tries}.onnx"),
                              input_names=["c0", "c1", "c2", "c3", "near", "reach", "guide", "trust"], output_names=["found", "score"], opset_version=17, dynamo=False)


# --- faster attention -------------------------------------------------------
def fuse(m, heads: int) -> int:
    """Replace the twelve small steps of vision transformer attention with one that graphics card drivers calculate in one go."""
    from onnx import helper
    g = m.graph
    made = {o: n for n in g.node for o in n.output}
    users: dict = {}
    for n in g.node:
        for i in n.input:
            users.setdefault(i, []).append(n)
    put, count = {}, 0
    for n in g.node:
        if n.op_type != "Softmax" or users[n.output[0]][0].op_type != "MatMul":
            continue
        times = users[n.output[0]][0]
        turn = users[times.output[0]][0]
        value = made.get(times.input[1])
        end = users[turn.output[0]][0]
        if (turn.op_type, end.op_type, value.op_type if value else "") != ("Transpose", "Reshape", "Gather"):
            continue
        start = made[made[value.input[0]].input[0]]
        q = [f"fused{count}{c}" for c in "qkv"]
        put[id(end)] = [helper.make_node("Split", [start.input[0]], q, axis=2, name=f"split{count}", **({"num_outputs": 3} if m.opset_import[0].version >= 18 else {})),
                        helper.make_node("MultiHeadAttention", q, [end.output[0]], num_heads=heads, domain="com.microsoft", name=f"attention{count}")]
        count += 1
    nodes = [x for n in g.node for x in put.get(id(n), [n])]
    need, keep = {o.name for o in g.output}, []
    for n in reversed(nodes):  # what fed only the replaced steps goes too
        if any(o in need for o in n.output):
            keep.append(n)
            need |= set(n.input)
    keep = [type(n).FromString(n.SerializeToString()) for n in reversed(keep)]
    del g.node[:]
    g.node.extend(keep)
    for t in [t for t in g.initializer if t.name not in need]:
        g.initializer.remove(t)
    m.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    return count


# --- smaller files ----------------------------------------------------------
def pack(src: Path, dst: Path, heads: int = 0) -> None:
    """Store weights in half precision, each only once. They are widened again while loading, so the GPU still calculates in full precision."""
    import hashlib

    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    m = onnx.load(str(src))
    if heads:
        print("attention replaced:", fuse(m, heads))
    g = m.graph
    weights = {t.name: numpy_helper.to_array(t) for t in g.initializer}
    nodes = []
    for n in g.node:
        if n.op_type == "Constant" and n.attribute[0].type == onnx.AttributeProto.TENSOR:
            weights[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
        else:
            nodes.append(n)
    seen, rename, first, inits = {}, {}, [], []
    for name, a in weights.items():
        key = (hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest(), a.shape, str(a.dtype))
        if key in seen:
            rename[name] = seen[key]
            continue
        seen[key] = name
        if a.dtype == np.float32 and a.size > 256 and np.abs(a).max() < 65000:
            inits.append(numpy_helper.from_array(a.astype(np.float16), name + "_h"))
            first.append(helper.make_node("Cast", [name + "_h"], [name], to=TensorProto.FLOAT))
        else:
            inits.append(numpy_helper.from_array(a, name))
    for n in nodes:
        for i, x in enumerate(n.input):
            n.input[i] = rename.get(x, x)
    outs = {o.name for o in g.output} & set(rename)
    first += [helper.make_node("Identity", [rename[o]], [o]) for o in outs]
    del g.node[:], g.initializer[:], g.value_info[:]
    g.node.extend(first + nodes)
    g.initializer.extend(inits)
    onnx.save(m, str(dst))
    print(dst.name, f"{src.stat().st_size / 1e6:.0f} -> {dst.stat().st_size / 1e6:.0f} MB")


def main() -> None:
    q = argparse.ArgumentParser()
    q.add_argument("source")
    q.add_argument("out", type=Path)
    q.add_argument("--parts", default="encode,prompt,start,step", help="graphs of a video model, or 'kinds', 'sweep', or 'pack' for a finished .onnx file or folder")
    q.add_argument("--heads", type=int, default=0, help="with pack: replace attention that has this many heads")
    a = q.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.parts == "kinds":
        return kinds(a.source, a.out)
    if a.parts == "sweep":
        return sweep(a.out)
    if a.parts == "pack":
        src = Path(a.source)
        for f in [src] if src.is_file() else sorted(src.glob("*.onnx")):
            pack(f, a.out / f.name, a.heads)
        for f in src.glob("graph.json") if src.is_dir() else []:
            (a.out / f.name).write_bytes(f.read_bytes())
        return
    m, edge = load(a.source)
    d = m.dtype
    size = m.config.vision_config.backbone_feature_sizes
    ch = (32, 64, 256)
    fe = [torch.randn(1, c, *s, dtype=d) for c, s in zip(ch, size)]
    names = ["high0", "high1", "low"]
    part = a.parts.split(",")
    with torch.inference_mode():
        def save(net, args, name, inputs, outputs, dynamic=None):
            f = a.out / f"{name}.onnx"
            torch.onnx.export(net, args, str(f), input_names=inputs, output_names=outputs, opset_version=17, dynamo=False, do_constant_folding=True, dynamic_axes=dynamic)
            print(name, f.stat().st_size // 10**6, "MB", flush=True)
        if "encode" in part:
            save(Encode(m), (torch.zeros(1, 1024, 1024, 3, dtype=torch.uint8),), "encode", ["picture"], names)
        if "prompt" in part:
            save(Prompt(m), (*fe, torch.rand(2, 3, 2, dtype=d) * 1000, torch.ones(2, 3, dtype=torch.int32)), "prompt", [*names, "points", "labels"], ["masks", "scores"],
                 {"points": {0: "clicks", 1: "count"}, "labels": {0: "clicks", 1: "count"}, "masks": {0: "clicks"}, "scores": {0: "clicks"}})
        mem, pos, ptr = Start(m, edge)(*fe, torch.zeros(1, 1, 1024, 1024, dtype=d))
        if "start" in part:
            save(Start(m, edge), (*fe, torch.ones(1, 1, 1024, 1024, dtype=d)), "start", [*names, "mask"], ["memory", "place", "pointer"])
        if "step" in part:
            bank = [mem] * SLOTS + [pos] * SLOTS + [ptr] * POINTERS
            save(Step(m, edge), (*fe, torch.arange(SLOTS), torch.ones(SLOTS), torch.arange(POINTERS).float(), torch.ones(POINTERS), *bank), "step",
                 [*names, "age", "age_on", "pointer_age", "pointer_on", *[f"m{i}" for i in range(SLOTS)], *[f"p{i}" for i in range(SLOTS)], *[f"o{i}" for i in range(POINTERS)]],
                 ["mask", "score", "memory", "place", "pointer"])
    (a.out / "graph.json").write_text(json.dumps({"slots": SLOTS, "pointers": POINTERS, "tokens": mem.shape[0], "side": 1024}))


if __name__ == "__main__":
    main()
