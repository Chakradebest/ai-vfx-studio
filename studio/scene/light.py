"""Where the light in the footage comes from, how strong it is compared with the sky, and its colors.

The reconstructed scene knows every surface and what it hides. So for any direction of the sun it can be said which places would be lit
and which would lie in shadow. The direction is right when the places that should be bright really are brighter than others of their kind.
"""

from __future__ import annotations

import cv2
import numpy as np

from studio.jobs.context import JobContext
from studio.scene import fuse

ALBEDO = {"road": 0.13, "pavement": 0.28, "grass": 0.12, "ground": 0.22, "floor": 0.28, "building": 0.42, "wall": 0.42, "tree": 0.07, "bush": 0.07, "water": 0.05, "ceiling": 0.6}


def linear(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _axes(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.cross(d, [0, 0, 1.0] if abs(d[2]) < 0.95 else [1.0, 0, 0])
    a /= np.linalg.norm(a)
    return a, np.cross(d, a)


def lit(all_v: np.ndarray, v: np.ndarray, n: np.ndarray, d: np.ndarray, cell: float) -> np.ndarray:
    """How much direct light places v with normals n get from direction d, 0..1, with the shadows of the whole scene."""
    a, b = _axes(d)
    p = np.stack([all_v @ a, all_v @ b], 1)
    lo = p.min(0) - 2 * cell
    size = np.ceil((p.max(0) - lo) / cell).astype(int) + 3
    if size.prod() > 3e6:
        cell *= float(np.sqrt(size.prod() / 3e6))
        size = np.ceil((p.max(0) - lo) / cell).astype(int) + 3
    top = np.full((size[1], size[0]), -1e30, np.float32)
    q = ((p - lo) / cell).astype(int)
    np.maximum.at(top, (q[:, 1], q[:, 0]), (all_v @ d).astype(np.float32))
    top = cv2.morphologyEx(top, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    w = v + n * 1.5 * cell  # a surface must not shade itself
    q = ((np.stack([w @ a, w @ b], 1) - lo) / cell).astype(np.float32) - 0.5
    m = len(q)
    q = np.concatenate([q, np.zeros((-m % 1024, 2), np.float32)]).reshape(-1, 1024, 2)
    over = cv2.remap(top, q[..., 0], q[..., 1], cv2.INTER_NEAREST, borderValue=-1e30).ravel()[:m]
    free = over < w @ d + 2.5 * cell
    return np.maximum(n @ d, 0) * free


def _directions(n: int, low: float = 4.0) -> np.ndarray:
    """Directions spread evenly over the sky, from low degrees above the horizon."""
    k = np.arange(4 * n) + 0.5
    z = k / (4 * n)
    a = np.pi * (1 + 5**0.5) * k
    d = np.stack([np.cos(a) * np.sqrt(1 - z * z), np.sin(a) * np.sqrt(1 - z * z), z], 1)
    d = d[z > np.sin(np.radians(low))]
    return d[:: max(1, len(d) // n)]


def cut_off(v: np.ndarray, voxel: float, cameras: list[tuple]) -> np.ndarray:
    """Places where the upper edge of the picture ends an object that goes on above. cameras are (r, t, project, height)."""
    near = np.zeros(len(v), bool)
    for r, t, project, height in cameras:
        c = v @ r.T + t
        uv = project(c)
        with np.errstate(invalid="ignore"):
            near |= (c[:, 2] > 0) & (uv[:, 1] > -0.01 * height) & (uv[:, 1] < 0.03 * height)
    j = np.flatnonzero(near)
    if not len(j):
        return np.zeros((0, 3))
    from scipy.spatial import cKDTree
    p = v[j[:: max(1, len(j) // 12000)]]
    tops = cKDTree(v[:: max(1, len(v) // 400_000), :2]).query_ball_point(p[:, :2], 3 * voxel)
    z = v[:: max(1, len(v) // 400_000), 2]
    return p[np.array([len(q) == 0 or z[q].max() < h + 4 * voxel for q, h in zip(tops, p[:, 2])])]


def estimate(a: dict, meta: dict, ctx: JobContext | None = None, cut: np.ndarray | None = None, known: np.ndarray | None = None) -> dict:
    """known are places of the real sun at that time and place, one per time zone, from the flight record of a drone.
    a and meta are a scene model from build.load. cut are places where the picture ends an object, see cut_off."""
    ctx = ctx or JobContext()
    seen = ~np.isin(a["owner"], [e["index"] for e in meta["objects"] if e.get("guessed")])
    faces = a["faces"][seen]
    owner = a["owner"][seen]
    v = a["vertices"]
    n, area = fuse.normals(v, faces)
    mid = v[faces].mean(1)
    color = linear(a["rgb"][faces].mean(1))
    lum = color @ np.float32([0.2126, 0.7152, 0.0722])
    kind = {e["index"]: e["kind"] for e in meta["objects"]}
    kinds = sorted(set(kind.values()))
    of = np.array([kinds.index(kind[o]) if o in kind else -1 for o in range(int(owner.max()) + 1)])[owner]
    ok = np.flatnonzero((of >= 0) & (area > 0) & (lum > 1e-4))
    rng = np.random.default_rng(0)


    pick = rng.choice(ok, min(45_000, len(ok)), replace=False)
    # Normals of single small triangles are rough; the average of the neighbourhood says how the surface lies.
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, faces[:, k], n * area[:, None])
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)
    pn = vn[faces[pick]].mean(1)
    pn /= np.maximum(np.linalg.norm(pn, axis=1, keepdims=True), 1e-9)
    pv, pk = mid[pick], of[pick]
    # Compared only with its own kind and roughly the same color, because dark paint is not shade. Shade is a little bluer than sunlight.
    chroma = np.round(np.log(color[pick] / lum[pick, None] + 1e-3)[:, [0, 2]] / 0.7).astype(int)
    group = np.unique(np.c_[pk, chroma], axis=0, return_inverse=True)[1].ravel()
    count = np.bincount(group)
    good = count[group] > 150
    pv, pn, pk, group, pick = pv[good], pn[good], pk[good], np.unique(group[good], return_inverse=True)[1], pick[good]
    if len(pv) < 2000:
        return _unknown(color, lum)
    y = np.log(lum[pick])
    size = np.bincount(group)

    def center(x: np.ndarray) -> np.ndarray:
        return x - (np.bincount(group, x) / size)[group]

    y = np.clip(center(y), -1.5, 1.5)
    y = center(y)
    coarse = v[:: max(1, len(v) // 160_000)]
    cell = 2.2 * meta["voxel"] * float(np.sqrt(len(v) / len(coarse)))

    more = np.zeros((0, 3), np.float32)
    if cut is not None and len(cut):  # what may go on above the picture
        high = float(np.ptp(v[:, 2]))
        few = cut[np.random.default_rng(0).permutation(len(cut))[:1200]]
        more = np.concatenate([few + [0, 0, h] for h in np.linspace(cell, 1.5 * high, 90)]).astype(np.float32)

    def score(d: np.ndarray) -> float:
        x = lit(coarse, pv, pn, d, cell)
        on = np.ones(len(x), bool)
        if len(more):
            on = (x == 0) | (lit(np.concatenate([coarse[:1], more]), pv, pn, d, cell) > 0) | (pn @ d <= 0)
        x = np.log(0.35 + x)
        m = np.bincount(group, on) + 1e-9
        x = (x - (np.bincount(group, x * on) / m)[group]) * on
        q = (y - (np.bincount(group, y * on) / m)[group]) * on
        s = float(np.sqrt((x * x).sum() / on.sum()))
        return float((x * q).sum() / on.sum() / max(s, 0.05)) / float(np.sqrt((q * q).sum() / on.sum()) + 1e-9)

    exact = False
    ds = _directions(200)
    r = np.empty(len(ds))
    for i, d in enumerate(ds):
        if i % 20 == 0:
            ctx.check()
            ctx.progress(0.7 * i / len(ds), "Trying directions")
        r[i] = score(d)
    best = ds[int(np.argmax(r))]
    top = float(r.max())
    if known is not None and len(known):
        q = np.array([score(d) if d[2] > 0.02 else -1.0 for d in known])
        q[0] += 0.05  # the first is what the clock of the file says
        i = int(np.argmax(q))
        if q[i] > 0.4 * top and np.degrees(np.arccos(np.clip(known[i] @ best, -1, 1))) < 30:
            best, top, exact = known[i], max(float(q[i]), top), True
    for reach in () if exact else (7.0, 3.5, 1.7, 0.8):
        e1, e2 = _axes(best)
        for k in np.arange(8) * np.pi / 4:
            d = best + np.tan(np.radians(reach)) * (np.cos(k) * e1 + np.sin(k) * e2)
            d /= np.linalg.norm(d)
            if d[2] > np.sin(np.radians(2)) and (q := score(d)) > top:
                best, top = d, q
        ctx.progress(0.9, "Refining")
    other = r[ds @ best < np.cos(np.radians(35))]
    margin = top - float(other.max()) if len(other) else top
    # Sun against sky: neighbours of one kind on level ground, one lit, one in shadow.
    x = lit(coarse, pv, pn, best, cell)
    flat = pn[:, 2] > 0.9
    on, off = flat & (x > 0.7 * best[2]), flat & (x == 0)
    ratio = _contrast(pv, pk, color[pick], on, off, 25 * meta["voxel"])
    if ratio is None:
        on, off = x > 0.6, x == 0
        ratio = _contrast(pv, pk, color[pick], on, off, 60 * meta["voxel"])
    sure = float(np.clip((top - 0.12) / 0.25, 0, 1) * np.clip(margin / 0.05, 0.2, 1))
    if exact:
        sure = 1.0
    if ratio is None or ratio.mean() < 1.15 or sure < 0.08:
        return _unknown(color, lum) | {"to_sun": best.tolist(), "score": top}
    most = _clear_sky(best[2])  # the air lets no more through, however dark a surface next to the sunny one is
    if ratio.mean() > most:
        ratio = ratio ** (np.log(most) / np.log(ratio.mean()))
    ratio = np.clip(ratio, 1.02, 14)
    sky = 1 / ratio
    sun = 1 - sky
    level = _level(meta, kind, owner, lum, np.isin(np.arange(len(faces)), pick[x > 0.6 * max(best[2], 0.3)]))
    elevation = float(np.degrees(np.arcsin(best[2])))
    return {"kind": "sun", "to_sun": best.tolist(), "elevation": elevation, "sure": sure, "score": top, "margin": margin, "source": "flight record" if exact else "picture",
            "ratio": ratio.tolist(),  # how much brighter level ground is in the sun, per color
            "sky": (level * sky).tolist(), "sun": (level * sun * np.pi / max(best[2], 0.12)).tolist(), "softness": 0.53}


def _clear_sky(height: float) -> float:
    """How much brighter level ground is in the sun than in the shade on the clearest day. height is the sine of the sun's elevation."""
    height = max(height, 0.03)
    direct = 1367 * 0.7 ** ((1 / height) ** 0.678) * height
    return 1 + direct / (40 + 90 * height)


def _contrast(p: np.ndarray, group: np.ndarray, color: np.ndarray, on: np.ndarray, off: np.ndarray, reach: float) -> np.ndarray | None:
    """Brightness in the light over brightness in the shade, per channel, from places of one kind close to each other."""
    cells = np.floor(p / reach).astype(np.int64)
    _, c = np.unique(np.c_[cells[:, :2], group], axis=0, return_inverse=True)
    c = c.ravel()
    n = int(c.max()) + 1
    a, b = np.bincount(c[on], minlength=n), np.bincount(c[off], minlength=n)
    use = np.flatnonzero((a >= 6) & (b >= 6))
    if len(use) < 2:
        return None
    out, weight = [], []
    logs = np.log(np.maximum(color, 1e-4))
    lum = logs @ np.array([0.2126, 0.7152, 0.0722])
    order = np.argsort(c, kind="stable")
    start, end = np.searchsorted(c[order], use), np.searchsorted(c[order], use, side="right")
    for s, e in zip(start, end):
        j = order[s:e]
        j = j[on[j] | off[j]]
        x, y = on[j].astype(float), lum[j]
        # Only where the predicted shadow really is a shadow. Elsewhere the measured surface is not exact enough to tell.
        r = ((x - x.mean()) * (y - y.mean())).mean() / max(x.std() * y.std(), 1e-9)
        if r < 0.3:
            continue
        out.append(np.median(logs[j[x > 0]], axis=0) - np.median(logs[j[x == 0]], axis=0))
        weight.append(min((x > 0).sum(), (x == 0).sum()) * r**4)
    if len(out) < 2:
        return None
    out, weight = np.array(out), np.array(weight, float)
    i = np.argsort(out.mean(1))
    w = np.cumsum(weight[i]) / weight.sum()
    mid = i[(w > 0.25) & (w < 0.8)]
    if not len(mid):
        mid = i[-1:]
    return np.exp(np.average(out[mid], axis=0, weights=weight[mid]))


def _level(meta: dict, kind: dict, owner: np.ndarray, lum: np.ndarray, on: np.ndarray) -> float:
    """Brightness that a white surface in the light would have in the picture."""
    out, weight = [], []
    for k, white in ALBEDO.items():
        j = on & np.isin(owner, [i for i, q in kind.items() if q == k])
        if j.sum() > 80:
            out.append(np.median(lum[j]) / white)
            weight.append(np.sqrt(j.sum()))
    return float(np.clip(np.exp(np.average(np.log(out), weights=weight)), 0.15, 6.0)) if out else 1.0


def _unknown(color: np.ndarray, lum: np.ndarray) -> dict:
    """No clear sun: the light is soft and comes from everywhere, a little more from above."""
    level = float(np.clip(np.median(lum) / 0.25, 0.1, 4.0)) if len(lum) else 1.0
    tint = np.ones(3)
    return {"kind": "soft", "to_sun": [0.25, -0.35, 0.9], "elevation": 64.0, "sure": 0.0, "ratio": [1.3] * 3,
            "sky": (level * 0.75 * tint).tolist(), "sun": (level * 0.25 * tint * np.pi).tolist(), "softness": 60.0}


def surroundings(views: list[tuple[np.ndarray, np.ndarray, np.ndarray]], size: tuple[int, int] = (1024, 512)) -> np.ndarray:
    """What was filmed as one picture of all directions, for reflections. views are (picture, 3 x 3 camera matrix, scene to camera).

    The layout is Blender's: longitude is atan2(y, x), from 180 degrees at the left edge to -180 at the right one.
    """
    w, h = size
    lon, lat = np.meshgrid(np.pi - (np.arange(w) + 0.5) / w * 2 * np.pi, np.pi / 2 - (np.arange(h) + 0.5) / h * np.pi)
    d = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1).astype(np.float32)
    total, weight = np.zeros((h, w, 3), np.float32), np.zeros((h, w), np.float32)
    for pic, k, r in views:
        c = d @ r.T.astype(np.float32)
        z = np.maximum(c[..., 2], 1e-6)
        x, y = c[..., 0] / z * k[0, 0] + k[0, 2], c[..., 1] / z * k[1, 1] + k[1, 2]
        ph, pw = pic.shape[:2]
        ok = (c[..., 2] > 0.05) & (x > 1) & (y > 1) & (x < pw - 1) & (y < ph - 1)
        s = cv2.remap(linear(pic), (x - 0.5).astype(np.float32), (y - 0.5).astype(np.float32), cv2.INTER_LINEAR)
        g = ok * np.minimum(np.minimum(x, pw - x) / pw, np.minimum(y, ph - y) / ph).astype(np.float32)
        g = np.maximum(g, 0) ** 2
        total += s * g[..., None]
        weight += g
    known = weight > 1e-6
    img = np.where(known[..., None], total / np.maximum(weight, 1e-6)[..., None], 0).astype(np.float32)
    # Directions that were never filmed take the colors of the nearest ones, softly.
    fill, amount = np.zeros_like(img), np.full((h, w), 1e-12, np.float32)
    m = known.astype(np.float32)
    wrap = lambda q: np.concatenate([q, q, q], 1)  # noqa: E731
    for s, g in ((3, 1.0), (12, 1e-2), (40, 1e-4), (130, 1e-6)):
        fill += g * cv2.GaussianBlur(wrap(img * m[..., None]), (0, 0), s)[:, w:2 * w]
        amount += g * cv2.GaussianBlur(wrap(m), (0, 0), s)[:, w:2 * w]
    fill /= amount[..., None]
    soft = cv2.GaussianBlur(cv2.erode(m, np.ones((9, 9), np.uint8)), (0, 0), 3)[..., None]
    return img * soft + fill * (1 - soft)
