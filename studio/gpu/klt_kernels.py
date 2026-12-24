"""CUDA kernels for corner detection and pyramidal Lucas-Kanade tracking, compiled at run time by NVIDIA Warp.

One launch handles all points, all pyramid levels and both directions. An earlier version made of many small
PyTorch calls was slower than the CPU, because launching a GPU operation costs more than one iteration of the math.

A pyramid is one flat array of vec3 (intensity, d/dx, d/dy); ``dims`` holds offset, width and height per level.
"""

from __future__ import annotations

import numpy as np
import warp as wp

from studio.core.errors import StudioError
from studio.tracking.anchor import Anchors

wp.config.quiet = True
wp.init()


@wp.kernel(enable_backward=False)
def _load(src: wp.array(dtype=wp.uint8), dst: wp.array(dtype=wp.float32)):
    i = wp.tid()
    dst[i] = wp.float32(src[i])


@wp.func
def _px(a: wp.array(dtype=wp.float32), o: wp.int32, w: wp.int32, h: wp.int32, x: wp.int32, y: wp.int32) -> wp.float32:
    return a[o + wp.clamp(y, 0, h - 1) * w + wp.clamp(x, 0, w - 1)]


@wp.kernel(enable_backward=False)
def _down(a: wp.array(dtype=wp.float32), so: wp.int32, sw: wp.int32, sh: wp.int32, do: wp.int32, dw: wp.int32):
    y, x = wp.tid()
    s = wp.float32(0.0)
    for j in range(-2, 3):
        wj = 6.0 - 2.0 * wp.float32(wp.abs(j)) if wp.abs(j) < 2 else 1.0
        for i in range(-2, 3):
            wi = 6.0 - 2.0 * wp.float32(wp.abs(i)) if wp.abs(i) < 2 else 1.0
            s += wi * wj * _px(a, so, sw, sh, 2 * x + i, 2 * y + j)
    a[do + y * dw + x] = s / 256.0


@wp.kernel(enable_backward=False)
def _gradient(a: wp.array(dtype=wp.float32), o: wp.int32, w: wp.int32, h: wp.int32, out: wp.array(dtype=wp.vec3)):
    y, x = wp.tid()
    # Scharr, scaled to intensity per pixel
    gx = (3.0 * (_px(a, o, w, h, x + 1, y - 1) - _px(a, o, w, h, x - 1, y - 1))
          + 10.0 * (_px(a, o, w, h, x + 1, y) - _px(a, o, w, h, x - 1, y))
          + 3.0 * (_px(a, o, w, h, x + 1, y + 1) - _px(a, o, w, h, x - 1, y + 1))) / 32.0
    gy = (3.0 * (_px(a, o, w, h, x - 1, y + 1) - _px(a, o, w, h, x - 1, y - 1))
          + 10.0 * (_px(a, o, w, h, x, y + 1) - _px(a, o, w, h, x, y - 1))
          + 3.0 * (_px(a, o, w, h, x + 1, y + 1) - _px(a, o, w, h, x + 1, y - 1))) / 32.0
    out[o + y * w + x] = wp.vec3(a[o + y * w + x], gx, gy)


MAX_WINDOW = 25 * 25


@wp.func
def _lk(src: wp.array(dtype=wp.vec3), dst: wp.array(dtype=wp.vec3), dims: wp.array(dtype=wp.vec3i), levels: wp.int32,
        radius: wp.int32, p: wp.vec2) -> wp.vec3:
    """Displaced position and 1 or 0 for success. The reference patch is sampled once per level."""
    ref = wp.zeros(shape=(MAX_WINDOW,), dtype=wp.vec3)
    d = wp.vec2(0.0, 0.0)
    ok = wp.float32(1.0)
    side = 2 * radius + 1
    area = wp.float32(side * side)
    for k in range(levels):
        lv = levels - 1 - k
        s = 1.0 / wp.float32(1 << lv)
        o, w, h = dims[lv][0], dims[lv][1], dims[lv][2]
        bx, by = p[0] * s, p[1] * s
        vx, vy = d[0] * s, d[1] * s
        # All window pixels share the same fractional offset, so the four weights are computed once.
        ix, iy = wp.int32(wp.floor(bx)), wp.int32(wp.floor(by))
        fx, fy = bx - wp.float32(ix), by - wp.float32(iy)
        w00, w10, w01, w11 = (1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy
        a, b, c = wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
        for j in range(side):
            y0 = wp.clamp(iy + j - radius, 0, h - 1) * w + o
            y1 = wp.clamp(iy + j - radius + 1, 0, h - 1) * w + o
            for i in range(side):
                x0 = wp.clamp(ix + i - radius, 0, w - 1)
                x1 = wp.clamp(ix + i - radius + 1, 0, w - 1)
                t = w00 * src[y0 + x0] + w10 * src[y0 + x1] + w01 * src[y1 + x0] + w11 * src[y1 + x1]
                ref[j * side + i] = t
                a += t[1] * t[1]
                b += t[1] * t[2]
                c += t[2] * t[2]
        det = a * c - b * b
        eig = (a + c - wp.sqrt((a - c) * (a - c) + 4.0 * b * b)) / (2.0 * area)
        if eig < 1.0e-3 or det < 1.0e-6:
            if lv == 0:
                ok = 0.0
            continue
        step = wp.float32(1.0)
        for _it in range(20):
            jx, jy = bx + vx, by + vy
            ix, iy = wp.int32(wp.floor(jx)), wp.int32(wp.floor(jy))
            fx, fy = jx - wp.float32(ix), jy - wp.float32(iy)
            w00, w10, w01, w11 = (1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy
            gx, gy = wp.float32(0.0), wp.float32(0.0)
            for j in range(side):
                y0 = wp.clamp(iy + j - radius, 0, h - 1) * w + o
                y1 = wp.clamp(iy + j - radius + 1, 0, h - 1) * w + o
                # Walk along the row and keep the right column: two reads per pixel instead of four.
                x = wp.clamp(ix - radius, 0, w - 1)
                u0, u1 = dst[y0 + x][0], dst[y1 + x][0]
                for i in range(side):
                    x = wp.clamp(ix + i - radius + 1, 0, w - 1)
                    v0, v1 = dst[y0 + x][0], dst[y1 + x][0]
                    t = ref[j * side + i]
                    e = w00 * u0 + w10 * v0 + w01 * u1 + w11 * v1 - t[0]
                    gx += e * t[1]
                    gy += e * t[2]
                    u0, u1 = v0, v1
            sx = wp.clamp((c * gx - b * gy) / det, -4.0, 4.0)
            sy = wp.clamp((a * gy - b * gx) / det, -4.0, 4.0)
            vx -= sx
            vy -= sy
            step = wp.max(wp.abs(sx), wp.abs(sy))
            if step < 0.01 or (lv > 0 and step < 0.05):
                break
        if lv == 0 and step > 0.1:
            ok = 0.0
        d = wp.vec2(vx / s, vy / s)
    return wp.vec3(p[0] + d[0], p[1] + d[1], ok)


@wp.kernel(enable_backward=False)
def _track(src: wp.array(dtype=wp.vec3), dst: wp.array(dtype=wp.vec3), dims: wp.array(dtype=wp.vec3i), levels: wp.int32,
           radius: wp.int32, fb_limit: wp.float32, pts: wp.array(dtype=wp.vec2), out: wp.array(dtype=wp.vec4)):
    n = wp.tid()
    p = pts[n]
    q = _lk(src, dst, dims, levels, radius, p)
    r = _lk(dst, src, dims, levels, radius, wp.vec2(q[0], q[1]))
    fb = wp.length(wp.vec2(r[0] - p[0], r[1] - p[1]))
    w, h = wp.float32(dims[0][1]), wp.float32(dims[0][2])
    ok = q[2] * r[2]
    if fb >= fb_limit or q[0] <= 4.0 or q[1] <= 4.0 or q[0] >= w - 5.0 or q[1] >= h - 5.0:
        ok = 0.0
    out[n] = wp.vec4(q[0], q[1], ok, fb)


@wp.kernel(enable_backward=False)
def _corner(p: wp.array(dtype=wp.vec3), w: wp.int32, h: wp.int32, out: wp.array(dtype=wp.float32)):
    y, x = wp.tid()
    if x < 8 or y < 8 or x >= w - 8 or y >= h - 8:
        out[y * w + x] = 0.0
        return
    a, b, c = wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
    for j in range(-2, 3):
        for i in range(-2, 3):
            g = p[(y + j) * w + x + i]
            a += g[1] * g[1]
            b += g[1] * g[2]
            c += g[2] * g[2]
    out[y * w + x] = 0.5 * (a + c - wp.sqrt((a - c) * (a - c) + 4.0 * b * b))


@wp.kernel(enable_backward=False)
def _peaks(s: wp.array(dtype=wp.float32), w: wp.int32, h: wp.int32, r: wp.int32, floor: wp.float32,
           out: wp.array(dtype=wp.vec3), count: wp.array(dtype=wp.int32)):
    y, x = wp.tid()
    v = s[y * w + x]
    if v <= floor:
        return
    for j in range(wp.max(0, y - r), wp.min(h, y + r + 1)):
        for i in range(wp.max(0, x - r), wp.min(w, x + r + 1)):
            u = s[j * w + i]
            if u > v or (u == v and (j < y or (j == y and i < x))):
                return
    n = wp.atomic_add(count, 0, 1)
    if n < out.shape[0]:
        out[n] = wp.vec3(wp.float32(x), wp.float32(y), v)


class GpuKlt:
    MAX_PEAKS = 20000

    def __init__(self, window: int, levels: int, fb_limit: float, device: str = "cuda:0"):
        if not wp.is_cuda_available():
            raise StudioError("no_cuda", "CUDA is not available for GPU tracking.", "Use the CPU tracker.")
        if window * window > MAX_WINDOW:
            raise ValueError("window is limited to 25 pixels")
        self.dev = device
        self.radius, self.levels, self.fb_limit = window // 2, levels + 1, fb_limit
        self.dims = None

    def _layout(self, h: int, w: int) -> None:
        d, o = [], 0
        for _ in range(self.levels):
            d.append((o, w, h))
            o += w * h
            w, h = (w + 1) // 2, (h + 1) // 2
        self.table, self.total = d, o
        self.dims = wp.array(np.array(d, np.int32), dtype=wp.vec3i, device=self.dev)
        n = d[0][1] * d[0][2]
        self.pin = wp.empty(n, dtype=wp.uint8, device="cpu", pinned=True)
        self.raw = wp.empty(n, dtype=wp.uint8, device=self.dev)
        self.gray = wp.empty(o, dtype=wp.float32, device=self.dev)
        self.score = wp.empty(n, dtype=wp.float32, device=self.dev)
        self.peaks = wp.empty(self.MAX_PEAKS, dtype=wp.vec3, device=self.dev)
        self.count = wp.zeros(1, dtype=wp.int32, device=self.dev)

    def pyramid(self, img: np.ndarray, reuse=None):
        """Upload a frame and build its pyramid, writing into ``reuse`` when it has the right size."""
        h, w = img.shape
        if self.dims is None or self.table[0][1:] != (w, h):
            self._layout(h, w)
            reuse = None
        self.pin.numpy()[:] = img.ravel()
        wp.copy(self.raw, self.pin)
        wp.launch(_load, w * h, [self.raw, self.gray], device=self.dev)
        out = reuse if reuse is not None and reuse.shape[0] == self.total else wp.empty(self.total, dtype=wp.vec3, device=self.dev)
        for i, (o, lw, lh) in enumerate(self.table):
            if i:
                so, sw, sh = self.table[i - 1]
                wp.launch(_down, (lh, lw), [self.gray, so, sw, sh, o, lw], device=self.dev)
            wp.launch(_gradient, (lh, lw), [self.gray, o, lw, lh, out], device=self.dev)
        wp.synchronize_device(self.dev)  # the pinned buffer is reused for the next frame
        return out

    def track(self, prev, cur, pts: np.ndarray):
        p = wp.array(np.ascontiguousarray(pts, np.float32), dtype=wp.vec2, device=self.dev)
        out = wp.empty(len(pts), dtype=wp.vec4, device=self.dev)
        wp.launch(_track, len(pts), [prev, cur, self.dims, self.levels, self.radius, self.fb_limit, p, out], device=self.dev)
        r = out.numpy()
        return r[:, :2].copy(), r[:, 2] > 0.5, r[:, 3].copy()

    def corners(self, cur, radius: int, quality: float) -> np.ndarray:
        _, w, h = self.table[0]
        wp.launch(_corner, (h, w), [cur, w, h, self.score], device=self.dev)
        strong = float(np.quantile(self.score[::61].numpy(), 0.999))
        self.count.zero_()
        wp.launch(_peaks, (h, w), [self.score, w, h, radius, max(quality * strong, 1e-3), self.peaks, self.count], device=self.dev)
        n = min(int(self.count.numpy()[0]), self.MAX_PEAKS)
        r = self.peaks[:n].numpy() if n else np.zeros((0, 3), np.float32)
        return r[np.lexsort((r[:, 0], r[:, 1]))]  # atomic order varies between runs; results must not


@wp.func
def _bilinear(img: wp.array2d(dtype=wp.uint8), x: wp.float32, y: wp.float32) -> wp.float32:
    h, w = img.shape[0], img.shape[1]
    x = wp.clamp(x, 0.0, wp.float32(w - 1))
    y = wp.clamp(y, 0.0, wp.float32(h - 1))
    x0, y0 = wp.int32(x), wp.int32(y)
    x1, y1 = wp.min(x0 + 1, w - 1), wp.min(y0 + 1, h - 1)
    fx, fy = x - wp.float32(x0), y - wp.float32(y0)
    top = wp.float32(img[y0, x0]) * (1.0 - fx) + wp.float32(img[y0, x1]) * fx
    low = wp.float32(img[y1, x0]) * (1.0 - fx) + wp.float32(img[y1, x1]) * fx
    return top * (1.0 - fy) + low * fy


@wp.func
def _patch(img: wp.array2d(dtype=wp.uint8), uvw: wp.array(dtype=wp.vec3), q: wp.vec2, a: wp.mat22, s: wp.array2d(dtype=wp.float32), i: wp.int32) -> wp.vec2:
    """Sample one warped patch into row i of s. Returns its weighted mean and deviation."""
    n = uvw.shape[0]
    mean = wp.float32(0.0)
    sq = wp.float32(0.0)
    for k in range(n):
        g = uvw[k]
        o = q + a * wp.vec2(g[0], g[1])
        v = _bilinear(img, o[0], o[1])
        s[i, k] = v
        mean += g[2] * v
        sq += g[2] * v * v
    return wp.vec2(mean, wp.max(wp.sqrt(wp.max(sq - mean * mean, 0.0)), 1.0))


@wp.kernel(enable_backward=False)
def _align_patches(img: wp.array2d(dtype=wp.uint8), uvw: wp.array(dtype=wp.vec3), slot: wp.array(dtype=wp.int32), t: wp.array2d(dtype=wp.float32),
                   sd: wp.array3d(dtype=wp.float32), p: wp.array(dtype=wp.vec2), a0: wp.array(dtype=wp.mat22), radius: wp.float32,
                   iterations: wp.int32, limit: wp.float32, s: wp.array2d(dtype=wp.float32), q: wp.array(dtype=wp.vec2),
                   a: wp.array(dtype=wp.mat22), ncc: wp.array(dtype=wp.float32)):
    """The same steps as Anchors._align in studio/tracking/anchor.py."""
    i = wp.tid()
    c = slot[i]
    n = uvw.shape[0]
    x = p[i]
    m = a0[i]
    for _ in range(iterations):
        st = _patch(img, uvw, x, m, s, i)
        d0, d1, d2 = wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
        d3, d4, d5 = wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
        for k in range(n):
            e = (s[i, k] - st[0]) / st[1] - t[c, k]
            d0 += sd[c, 0, k] * e
            d1 += sd[c, 1, k] * e
            d2 += sd[c, 2, k] * e
            d3 += sd[c, 3, k] * e
            d4 += sd[c, 4, k] * e
            d5 += sd[c, 5, k] * e
        w = wp.mat22(1.0 + d2 / radius, d3 / radius, d4 / radius, 1.0 + d5 / radius)
        if wp.determinant(w) <= 0.3:
            break
        m = m * wp.inverse(w)
        step = m * wp.vec2(d0, d1)
        x = x - step
        if (wp.abs(step[0]) <= 0.01 and wp.abs(step[1]) <= 0.01) or wp.length(x - p[i]) >= 2.0 * limit:
            break
    st = _patch(img, uvw, x, m, s, i)
    r = wp.float32(0.0)
    for k in range(n):
        r += uvw[k][2] * t[c, k] * (s[i, k] - st[0]) / st[1]
    q[i] = x
    a[i] = m
    ncc[i] = r


@wp.kernel(enable_backward=False)
def _store_patches(slot: wp.array(dtype=wp.int32), t: wp.array2d(dtype=wp.float32), sd: wp.array3d(dtype=wp.float32),
                   all_t: wp.array2d(dtype=wp.float32), all_sd: wp.array3d(dtype=wp.float32)):
    i = wp.tid()
    for k in range(t.shape[1]):
        all_t[slot[i], k] = t[i, k]
        for j in range(6):
            all_sd[slot[i], j, k] = sd[i, j, k]


class GpuAnchors(Anchors):
    """Drift correction with the alignment on the GPU. Patches are made on the CPU, which few points need per frame."""

    def __init__(self, device: str = "cuda:0", **kw):
        super().__init__(**kw)
        self.dev = device
        self.uvw = wp.array(np.stack([self.u, self.v, self.w], 1), dtype=wp.vec3, device=device)
        self.gt = self.gsd = self.scratch = None

    def _grow(self, size: int) -> None:
        super()._grow(size)
        self.gt, self.gsd = wp.array(self.t, device=self.dev), wp.array(self.sd, device=self.dev)

    def _store(self, slots: np.ndarray, t: np.ndarray, sd: np.ndarray) -> None:
        super()._store(slots, t, sd)
        where = wp.array(slots.astype(np.int32), device=self.dev)
        wp.launch(_store_patches, len(slots), device=self.dev, inputs=[
            where, wp.array(t, device=self.dev), wp.array(sd, device=self.dev)], outputs=[self.gt, self.gsd])

    def _solve(self, img: np.ndarray, p: np.ndarray, limit: float):
        n, d = len(p), self.dev
        if self.scratch is None or len(self.scratch) < n:
            self.scratch = wp.zeros((max(n, 1024), len(self.u)), dtype=wp.float32, device=d)
        q, a, ncc = wp.zeros(n, dtype=wp.vec2, device=d), wp.zeros(n, dtype=wp.mat22, device=d), wp.zeros(n, dtype=wp.float32, device=d)
        wp.launch(_align_patches, n, device=d, inputs=[
            wp.array(img, dtype=wp.uint8, device=d), self.uvw, wp.array(self.slot.astype(np.int32), device=d), self.gt, self.gsd,
            wp.array(p.astype(np.float32), dtype=wp.vec2, device=d), wp.array(self.a, dtype=wp.mat22, device=d),
            float(self.radius), self.iterations, float(limit)], outputs=[self.scratch, q, a, ncc])
        return q.numpy(), a.numpy(), ncc.numpy()
