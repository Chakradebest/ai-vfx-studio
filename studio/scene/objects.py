"""Which part of the model is what: every view is labelled, the labels are voted onto the surface, and connected parts become objects."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from studio.ai.models import is_installed, model_path
from studio.ai.runtime import Graph, trusted
from studio.scene.stereo import H, View, W

LW, LH = 768, 432  # size of a label picture
NAMES: list[str] = json.loads((Path(__file__).parent / "kinds.json").read_text(encoding="utf-8"))

# The model knows 150 kinds. These belong together in a scene model; the rest keep their own name.
SAME = {"building": ("building", "house", "skyscraper", "hovel", "tower", "windowpane", "awning", "canopy", "door", "screen door", "blind"),
        "tree": ("tree", "palm"), "bush": ("plant", "flower"), "road": ("road", "runway", "dirt track", "path"), "pavement": ("sidewalk",),
        "ground": ("earth", "land", "sand", "rock", "field"), "hill": ("hill", "mountain"), "water": ("water", "sea", "river", "lake", "swimming pool", "waterfall", "fountain"),
        "car": ("car", "van", "minibike"), "truck": ("truck", "bus"), "stairs": ("stairs", "stairway", "step", "escalator"), "fence": ("fence", "railing", "bannister"),
        "chair": ("chair", "armchair", "seat", "swivel chair", "stool"), "sofa": ("sofa", "ottoman"), "table": ("table", "desk", "coffee table", "counter", "countertop", "kitchen island", "pool table", "buffet"),
        "cabinet": ("cabinet", "wardrobe", "shelf", "chest of drawers", "bookcase", "case"), "lamp": ("lamp", "light", "chandelier", "sconce", "streetlight"),
        "screen": ("television receiver", "screen", "crt screen", "monitor", "computer"), "sign": ("signboard", "poster", "trade name", "bulletin board"),
        "pole": ("pole", "column", "traffic light", "flag"), "box": ("box", "barrel", "basket", "bag"), "cushion": ("cushion", "pillow", "blanket", "towel")}
OUTDOORS = {"wall": "building"}  # seen from outside, a wall is part of a building
INDOORS = {"building": "wall"}
SPREAD = {"road", "pavement", "ground", "grass", "water", "floor", "ceiling", "rug", "hill"}  # one object each, however many pieces
MOBILE = ("car", "truck", "person", "boat", "animal", "bicycle", "airplane", "ship")  # can move, so it is checked whether it does
SKY = NAMES.index("sky")

GROUPS = sorted({*SAME, *(n for n in NAMES if not any(n in v for v in SAME.values()))})
TO_GROUP = np.array([GROUPS.index(next((g for g, v in SAME.items() if n in v), n)) for n in NAMES])


@dataclass
class Thing:
    kind: str
    verts: np.ndarray  # vertex numbers
    sure: float


class Labeller:
    """Names every pixel of a view, with outlines from the mask model when it is there.

    The recognition model looks at 896 x 512 pixels. The whole picture at that size shows what large surfaces are, such as a flat roof.
    Small things, such as houses in the distance and cars, are only recognized on enlarged parts of it. So both are combined.
    """

    def __init__(self, parts: int = 3, patient: int = 1, sam=None):
        f = model_path("upernet-convnext-tiny") / "kinds.onnx"
        x = np.random.default_rng(0).integers(0, 255, (1, 512, 896, 3), np.uint8)
        self.g: Graph = trusted("upernet-convnext-tiny/kinds", f, None, {"picture": x})
        self.busy = threading.Lock()  # the graphics card does one thing at a time; the rest runs beside it
        self.parts = parts if self.g.gpu else patient  # every part takes about a second on a processor
        self.sam = sam
        if sam is None and is_installed("edgetam"):
            from studio.segmentation.sam import SamEngine
            self.sam = SamEngine("edgetam")

    def _shares(self, rgb: np.ndarray) -> np.ndarray:
        how = cv2.INTER_AREA if rgb.shape[1] > 896 else cv2.INTER_CUBIC
        x = cv2.resize(rgb, (896, 512), interpolation=how)[None]
        with self.busy:
            p = self.g(picture=x)["kinds"][0]  # (150, 128, 224)
        share = np.zeros((len(GROUPS), *p.shape[1:]), np.float32)
        np.add.at(share, TO_GROUP, p)
        return share

    def shares(self, rgb: np.ndarray, parts: int | None = None) -> np.ndarray:
        """How likely every pixel belongs to every group, (groups, LH, LW)."""
        whole = np.stack([cv2.resize(s, (LW, LH), interpolation=cv2.INTER_LINEAR) for s in self._shares(rgb)])
        n = min(self.parts, parts or self.parts)
        if n < 2:
            return whole
        h, w = rgb.shape[:2]
        tw, th = 2 * w // (n + 1), 2 * h // (n + 1)  # neighbours overlap by half
        near, weight = np.zeros_like(whole), np.zeros((LH, LW), np.float32)
        for a in range(n):
            for b in range(n):
                x, y = b * (w - tw) // (n - 1), a * (h - th) // (n - 1)
                s = self._shares(rgb[y:y + th, x:x + tw])
                x0, x1, y0, y1 = x * LW // w, (x + tw) * LW // w, y * LH // h, (y + th) * LH // h
                fade = (np.outer(np.hanning(y1 - y0 + 2)[1:-1], np.hanning(x1 - x0 + 2)[1:-1]) + 1e-3).astype(np.float32)
                for k in np.flatnonzero(s.max((1, 2)) > 0.02):
                    near[k, y0:y1, x0:x1] += cv2.resize(s[k], (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) * fade
                weight[y0:y1, x0:x1] += fade
        near /= weight
        out = 0.4 * whole + 0.6 * near
        # What moves is small, and seen from afar the whole picture misses it.
        m = [GROUPS.index(g) for g in MOBILE]
        out[m] = np.maximum(out[m], 0.9 * near[m])
        return out / out.sum(0)

    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(share of every group per pixel, sky, regions with a clean outline) at LH x LW."""
        up = self.shares(rgb)
        parts = []
        if self.sam:
            # Regions with a clean outline take the kinds their pixels have on average. Small ones last, because they lie on large ones.
            with self.busy:
                found = self.sam.everything(rgb, (16, 12), least=0.0006, most=0.5, alike=0.7)
            some = np.flatnonzero(up.max((1, 2)) > 0.02)
            raw = up[some]
            for m in sorted(found, key=lambda m: -m["on"].sum()):
                on = cv2.resize(m["mask"], (LW, LH), interpolation=cv2.INTER_LINEAR) > 0
                if on.sum() < 24:
                    continue
                mean = raw[:, on].mean(1)
                k = int(mean.argmax())
                if mean[k] > 0.45:
                    y, x = np.nonzero(on)
                    up[some[:, None], y, x] = 0.3 * raw[:, y, x] + 0.7 * mean[:, None]
                    if GROUPS[some[k]] not in SPREAD:
                        parts.append(on)
        sky = cv2.dilate((up.argmax(0) == TO_GROUP[SKY]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        return up.astype(np.float16), sky, np.array(parts, bool).reshape(-1, LH, LW)


def find_passing(views: list[View], shares: list[np.ndarray]) -> int:
    """Marks what moves. A parked car is a car in every view that shows its place; a driving one leaves an empty road behind.

    Sets View.passing and returns how many such things were found.
    """
    kinds = [GROUPS.index(g) for g in MOBILE]
    sure = [cv2.resize(s[kinds].astype(np.float32).sum(0), (W, H), interpolation=cv2.INTER_LINEAR) for s in shares]
    around = [cv2.dilate(s, np.ones((9, 9), np.uint8)) for s in sure]  # a little slack for errors of distance
    count = 0
    for i, v in enumerate(views):
        n, lab, stats, _ = cv2.connectedComponentsWithStats((sure[i] > 0.35).astype(np.uint8), connectivity=8)
        v.passing = np.zeros((H, W), bool)
        if n < 2:
            continue
        ys, xs = np.nonzero(lab)
        of = lab[ys, xs]
        p = v.points()[ys, xs]
        seen, same = np.zeros(n), np.zeros(n)
        for j, o in enumerate(views):
            if j == i:
                continue
            k, x, y, _ = see(o, p, 0.04)
            num = np.bincount(of[k], minlength=n)
            there = num > 0.3 * stats[:, cv2.CC_STAT_AREA]
            seen += there
            same += there * np.bincount(of[k], around[j][y.astype(int), x.astype(int)] > 0.3, n) / np.maximum(num, 1)
        gone = same < 0.5 * np.maximum(seen, 1)
        gone[0] = False
        count += int(gone.sum())
        v.passing = cv2.dilate(gone[lab].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    return count


def see(v: View, p: np.ndarray, near: float = 0.02) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Which points a view sees without anything in front: numbers, pixel x and y, distance."""
    uv, z = v.project(p)
    j = np.flatnonzero((z > 1e-6) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < W) & (uv[:, 1] < H))
    x, y = uv[j, 0].astype(np.int32), uv[j, 1].astype(np.int32)
    m = np.abs(v.depth[y, x] / z[j] - 1) < near
    if v.passing is not None:  # the surface behind a passing car is hidden, not seen
        m &= ~v.passing[y, x]
    return j[m], uv[j[m], 0], uv[j[m], 1], z[j[m]]


def vote(vert: np.ndarray, views: list[View], shares: list[np.ndarray]) -> np.ndarray:
    """Weight of every group at every vertex."""
    out = np.zeros((len(vert), len(GROUPS)), np.float32)
    for v, s in zip(views, shares):
        j, x, y, z = see(v, vert, 0.03)
        x, y = (x * LW / W).astype(int), (y * LH / H).astype(int)
        for k in np.flatnonzero(s.max((1, 2)) > 0.05):
            out[j, k] += s[k, y, x] / z  # nearer views see more
    return out


def _components(e: np.ndarray, lab: np.ndarray, n: int) -> tuple[int, np.ndarray]:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    same = lab[e[:, 0]] == lab[e[:, 1]]
    q = e[same]
    return connected_components(coo_matrix((np.ones(len(q), bool), (q[:, 0], q[:, 1])), (n, n)), directed=False)


def _cut(vert: np.ndarray, edges: np.ndarray, lab: np.ndarray, area: np.ndarray, views: list[View], parts: list[np.ndarray]) -> np.ndarray:
    """Split touching objects of one kind, such as neighbouring buildings. Returns for every edge whether it holds two parts together.

    Regions found in the pictures first cut the surface into pieces. Pieces that lie in one region in enough views belong together,
    so a roof stays with its walls while two houses come apart.
    """
    n = len(vert)
    apart, joined = np.zeros(len(edges), np.float32), np.zeros(len(edges), np.float32)
    inside: list[tuple[np.ndarray, np.ndarray]] = []  # per view: vertices seen, and in which regions they are
    todo = ~np.isin(lab, [GROUPS.index(g) for g in SPREAD])
    pick = np.flatnonzero(todo)
    where = np.full(n, -1)
    for v, ps in zip(views, parts):
        if not len(ps):
            inside.append((np.zeros(0, int), np.zeros((0, 0), bool)))
            continue
        j, x, y, _ = see(v, vert[pick], 0.03)
        hit = ps[:, (y * LH / H).astype(int), (x * LW / W).astype(int)]  # (regions, vertices)
        j = pick[j]
        inside.append((j, hit))
        # The smallest region that is not a mere detail speaks for a vertex.
        size = ps.reshape(len(ps), -1).sum(1)
        own = np.full(len(j), -1)
        for m in np.argsort(-size):
            if size[m] > 60 * LW * LH / (512 * 288):
                own[hit[m]] = m
        where[:] = -2
        where[j] = own
        a, b = where[edges[:, 0]], where[edges[:, 1]]
        both = (a > -2) & (b > -2) & ((a >= 0) | (b >= 0))  # the outline of one of them is enough
        joined[both & (a == b)] += 1
        apart[both & (a != b)] += 1
    same = lab[edges[:, 0]] == lab[edges[:, 1]]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    def pieces(hold: np.ndarray) -> tuple[int, np.ndarray]:
        q = edges[hold]
        return connected_components(coo_matrix((np.ones(len(q), bool), (q[:, 0], q[:, 1])), (n, n)), directed=False)

    # What no view shows, such as a dark gap between two houses, must not connect them. So first come the parts with evidence.
    hold = same & (joined > apart)
    k, piece = pieces(hold)
    firm = (np.bincount(piece, minlength=k) > 150)[piece]
    hold |= same & (joined == apart) & ~firm[edges[:, 0]] & ~firm[edges[:, 1]]
    k, piece = pieces(hold)
    count = np.bincount(piece, minlength=k)
    seam = edges[same & ~hold]
    pairs = np.sort(piece[seam], 1)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    if not len(pairs):
        return same
    pairs, length = np.unique(pairs, axis=0, return_counts=True)
    root = np.arange(k)

    def top(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    large = count > 150
    ids = np.unique(pairs[large[pairs].all(1)])
    slot = np.full(k, -1)
    slot[ids] = np.arange(len(ids))
    together, seen = np.zeros((len(ids), len(ids)), np.float32), np.zeros((len(ids), len(ids)), np.float32)
    for j, hit in inside:
        if not len(j):
            continue
        s = slot[piece[j]]
        ok = s >= 0
        s, h = s[ok], hit[:, ok]
        num = np.bincount(s, minlength=len(ids))
        there = num > np.maximum(25, 0.15 * count[ids])
        share = np.stack([np.bincount(s[x], minlength=len(ids)) for x in h]) / np.maximum(num, 1) if len(h) else np.zeros((1, len(ids)))
        full = ((share > 0.65) & there).astype(np.float32)
        together += np.minimum(1, full.T @ full)
        seen += np.outer(there, there)
    order = np.argsort(-np.array([together[slot[a], slot[b]] / max(1, seen[slot[a], slot[b]]) if slot[a] >= 0 and slot[b] >= 0 else 2 for a, b in pairs]))
    for i in order:
        a, b = pairs[i]
        if slot[a] < 0 or slot[b] < 0:  # small pieces go with the neighbour they share the longest seam with
            continue
        if together[slot[a], slot[b]] > 0.3 * max(1, seen[slot[a], slot[b]]):
            root[top(a)] = top(b)
    for i in np.argsort(-length):
        a, b = pairs[i]
        if (slot[a] < 0) != (slot[b] < 0) or (slot[a] < 0 and slot[b] < 0):
            s, o = (a, b) if slot[a] < 0 else (b, a)
            if top(s) == s and top(o) != s:
                root[s] = top(o)
    final = np.array([top(i) for i in range(k)])[piece]
    return same & (final[edges[:, 0]] == final[edges[:, 1]])


def _roofs(vert: np.ndarray, edges: np.ndarray, lab: np.ndarray, area: np.ndarray, voxel: float) -> np.ndarray:
    """From above a flat roof looks like a road or bare ground. But it lies high over its surroundings and borders on a building."""
    n = len(vert)
    k, comp = _components(edges, lab, n)
    size = np.bincount(comp, area, k)
    house = GROUPS.index("building")
    a, b = comp[edges[:, 0]], comp[edges[:, 1]]
    la, lb = lab[edges[:, 0]], lab[edges[:, 1]]
    cut = a != b
    rim = np.bincount(np.r_[a[cut], b[cut]], minlength=k)
    beside = np.bincount(a[cut & (lb == house)], minlength=k) + np.bincount(b[cut & (la == house)], minlength=k)
    kind = np.zeros(k, int)
    kind[comp] = lab
    ask = np.flatnonzero(np.isin(kind, [GROUPS.index(g) for g in SPREAD]) & (size > 20 * voxel * voxel) & (size < 0.05 * area.sum()) & (beside > 0.25 * rim))
    order = np.argsort(comp, kind="stable")
    start = np.searchsorted(comp[order], ask)
    end = np.searchsorted(comp[order], ask, side="right")
    out = lab.copy()
    for s, e in zip(start, end):
        j = order[s:e]
        p = vert[j]
        lo, hi = p[:, :2].min(0), p[:, :2].max(0)
        wide = float((hi - lo).max())
        more = 0.25 * wide + 12 * voxel
        near = ((vert[:, :2] > lo - more) & (vert[:, :2] < hi + more)).all(1)
        rise = float(np.median(p[:, 2]) - np.percentile(vert[near, 2], 4))
        if rise > 5 * voxel and rise > 0.08 * wide:
            out[j] = house
    return out


SMALL = {"car", "truck", "person", "boat", "bench", "sign", "pole", "lamp", "box", "animal", "bicycle", "flower", "book", "bottle", "vase"}


def separate(vert: np.ndarray, edges: np.ndarray, votes: np.ndarray, area: np.ndarray, voxel: float, views: list[View], parts: list[np.ndarray]) -> list[Thing]:
    """Connected parts of one kind, after the votes were smoothed and small islands went to what surrounds them. area is per vertex."""
    from scipy.sparse import coo_matrix
    n = len(vert)

    def much(*names: str) -> float:
        return sum(float(votes[:, GROUPS.index(g)].sum()) for g in names)

    outdoors = much("building", "road", "tree", "grass") > much("floor", "ceiling", "rug")
    for a, b in (OUTDOORS if outdoors else INDOORS).items():
        votes[:, GROUPS.index(b)] += votes[:, GROUPS.index(a)]
        votes[:, GROUPS.index(a)] = 0
    votes[:, TO_GROUP[SKY]] = 0
    used = np.flatnonzero(votes.sum(0) > 2e-5 * votes.sum())
    p = votes[:, used] / np.maximum(votes[:, used].sum(1, keepdims=True), 1e-9)
    m = coo_matrix((np.ones(len(edges), np.float32), (edges[:, 0], edges[:, 1])), (n, n)).tocsr()
    m = m + m.T
    deg = np.maximum(np.asarray(m.sum(1)).ravel(), 1)[:, None]
    q = p.copy()
    for _ in range(5):
        q = 0.4 * p + 0.6 * (m @ q) / deg
    lab = used[q.argmax(1)]
    whole = float(area.sum())
    crumb = 45 * voxel * voxel
    if outdoors:
        lab = _roofs(vert, edges, lab, area, voxel)
    for least, share in ((crumb, 0.0), (0.004 * whole, 0.62), (0.012 * whole, 0.8)):  # crumbs always, larger islands only when one neighbour surrounds them
        k, comp = _components(edges, lab, n)
        size = np.bincount(comp, area, k)
        a, b = comp[edges[:, 0]], comp[edges[:, 1]]
        cut = a != b
        pair = np.concatenate([np.stack([a[cut], b[cut]], 1), np.stack([b[cut], a[cut]], 1)])
        code, c = np.unique(pair[:, 0].astype(np.int64) * k + pair[:, 1], return_counts=True)
        frm, to = code // k, code % k
        total = np.bincount(frm, c, k)
        kind = np.zeros(k, int)
        kind[comp] = lab
        order = np.lexsort((c, frm))
        last = np.r_[frm[order][1:] != frm[order][:-1], True] if len(order) else np.zeros(0, bool)
        best, amount = np.full(k, -1), np.zeros(k)
        best[frm[order][last]], amount[frm[order][last]] = to[order][last], c[order][last]
        move = (size < least) & (best >= 0) & (amount >= share * total) & (size < 0.7 * np.where(best >= 0, size[best], 0))
        if share:  # a car stands on the road and is surrounded by it, and is still a car
            move &= ~np.isin(kind, [GROUPS.index(g) for g in GROUPS if g not in SPREAD and g not in ("tree", "bush", "building", "wall")])
            # A house among trees is surrounded too. It only goes when the pictures themselves are not sure of it.
            slot = np.full(len(GROUPS), -1)
            slot[used] = np.arange(len(used))
            own, other = p[np.arange(n), np.maximum(slot[lab], 0)], p[np.arange(n), np.maximum(slot[kind[best[comp]]], 0)]
            lead = np.bincount(comp, (own - other) * area, k) / np.maximum(size, 1e-12)
            move &= lead < 0.12
        lab = np.where(move, kind[best], kind)[comp]
    hold = _cut(vert, edges, lab, area, views, parts)
    from scipy.sparse.csgraph import connected_components
    e = edges[hold]
    k, comp = connected_components(coo_matrix((np.ones(len(e), bool), (e[:, 0], e[:, 1])), (n, n)), directed=False)
    size = np.bincount(comp, area, k)
    order = np.argsort(comp, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(comp[order])) + 1, n]
    members = dict(zip(comp[order][ends - 1].tolist(), np.split(order, ends[:-1])))
    things = []
    for g in np.unique(lab):
        name = GROUPS[g]
        cs = np.unique(comp[lab == g])
        score = p[:, np.flatnonzero(used == g)[0]]
        least = crumb if name in SMALL else max(4 * crumb, 0.0006 * whole)
        if name in SPREAD:
            groups = [np.concatenate([members[c] for c in cs])]
        else:
            groups = [members[c] for c in cs if size[c] > least]
        things += [Thing(name, np.sort(j), float(score[j].mean())) for j in groups if len(j) > 30]
    # What is too small to be an object goes with the object nearest to it, so that no part of the surface is lost.
    of = np.full(n, -1)
    for i, t in enumerate(things):
        of[t.verts] = i
    lost = np.flatnonzero(of < 0)
    if len(lost) and len(things):
        from scipy.spatial import cKDTree
        have = np.flatnonzero(of >= 0)
        away, near = cKDTree(vert[have]).query(vert[lost])
        of[lost] = of[have[near]]
        of[lost[away > 4 * voxel]] = int(np.argmax([area[t.verts].sum() for t in things]))  # a loose scrap must not deform a small object
        things = [Thing(t.kind, np.flatnonzero(of == i), t.sure) for i, t in enumerate(things)]
    return sorted(things, key=lambda t: -area[t.verts].sum())


def footprint(xy: np.ndarray, cell: float) -> list[np.ndarray]:
    """Outlines of an object seen from above, in scene units."""
    lo = xy.min(0) - 3 * cell
    n = np.ceil((xy.max(0) + 3 * cell - lo) / cell).astype(int) + 1
    img = np.zeros((n[1], n[0]), np.uint8)
    q = ((xy - lo) / cell).astype(int)
    img[q[:, 1], q[:, 0]] = 255
    img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    cs, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = sorted((c for c in cs if len(c) > 2), key=cv2.contourArea, reverse=True)
    least = 0.02 * sum(cv2.contourArea(c) for c in cs)
    return [cv2.approxPolyDP(c, 1.0, True)[:, 0] * cell + lo + cell / 2 for c in cs[:60] if cv2.contourArea(c) >= least]
