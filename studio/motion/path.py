"""Where a rigid object is on every frame, from points on it and the solved camera.

Seen by a known camera, an object has one freedom that its picture cannot show: twice as large and twice as far away looks the same.
What settles it is the ground it stands on. Without ground it is the rule that things do not shake just because the camera does.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import bsr_matrix, coo_matrix, csc_matrix, identity
from scipy.sparse.linalg import splu

from studio.core.transforms import rotvec_to_matrix

UP = np.array([0.0, 0.0, 1.0])


@dataclass
class Path:
    """Object to scene: x_scene = r[i] @ x + t[i]."""

    r: np.ndarray
    t: np.ndarray
    x: np.ndarray  # points on the object


@dataclass
class Shot:
    """The camera of every frame in scene coordinates, and what was seen, as pictures at distance 1."""

    r: np.ndarray
    t: np.ndarray
    f: np.ndarray  # source pixels
    frame: np.ndarray  # number of the frame, per observation
    point: np.ndarray
    n: np.ndarray

    @property
    def eye(self) -> np.ndarray:
        return -np.einsum("nji,nj->ni", self.r, self.t)


def rotvec(r: np.ndarray) -> np.ndarray:
    """Rotation vectors of small or large rotations, (n, 3)."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(r).as_rotvec()


def _seen(s: Shot, p: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.einsum("nij,nj->ni", p.r[s.frame], p.x[s.point])
    q = np.einsum("nij,nj->ni", s.r[s.frame], a + p.t[s.frame]) + s.t[s.frame]
    z = np.maximum(q[:, 2], 1e-9)
    return a, q, (q[:, :2] / z[:, None] - s.n) * s.f[s.frame, None]


def errors(s: Shot, p: Path) -> np.ndarray:
    """Distance in source pixels between where points are seen and where the path puts them."""
    return np.linalg.norm(_seen(s, p)[2], axis=1)


@dataclass
class Rules:
    pixel: float = 0.5  # expected error of an observation
    calm: float = 1.5  # how fast movement may change, in pixels per frame
    depth: tuple | None = None  # (observation, distance by the depth model, allowed relative error)
    ground: Callable | None = None  # height of the ground at places (n, 2)
    height: float = 0.0  # of the object's origin over the ground
    level: float = 0.0  # allowed tilt in radians; 0 allows any
    upright: np.ndarray | None = None  # what is up on the object
    points: bool = True  # also move the points


def refine(s: Shot, p: Path, k: Rules, rounds: int = 12) -> Path:
    """Least squares over all frames and points at once, with outliers weighed down."""
    nf, nx = len(p.r), len(p.x)
    p = Path(p.r.copy(), p.t.copy(), p.x.copy())
    damp = 1e-4
    last = None
    seen = np.bincount(s.point, minlength=nx) > 0
    for it in range(rounds):
        a, q, e = _seen(s, p)
        z = np.maximum(q[:, 2], 1e-9)
        f = s.f[s.frame]
        size = np.linalg.norm(e, axis=1) / k.pixel
        w = 1 / (1 + (size / 2.5) ** 2) / k.pixel**2
        w[q[:, 2] <= 1e-6] = 0
        jp = np.zeros((len(z), 2, 3))
        jp[:, 0, 0] = jp[:, 1, 1] = f / z
        jp[:, :, 2] = -q[:, :2] / z[:, None] ** 2 * f[:, None]
        rc = s.r[s.frame]
        to = jp @ rc  # scene to picture
        jf = np.concatenate([-to @ _cross(a), to], 2)  # turn, shift
        jx = to @ p.r[s.frame]
        cost = float((np.log1p((size / 2.5) ** 2) * 2.5**2).sum())
        wj = w[:, None, None] * jf
        hf = _sum(s.frame, np.einsum("nki,nkj->nij", wj, jf), nf)
        gf = _sum(s.frame, np.einsum("nki,nk->ni", wj, e), nf)
        hx = _sum(s.point, np.einsum("nki,nkj->nij", w[:, None, None] * jx, jx), nx)
        gx = _sum(s.point, np.einsum("nki,nk->ni", w[:, None, None] * jx, e), nx)
        hfx = np.einsum("nki,nkj->nij", wj, jx)
        if k.depth is not None and len(k.depth[0]):
            o, zd, tol = k.depth
            d = np.log(np.maximum(q[o, 2], 1e-9) / zd)
            fr = s.frame[o]
            mid = np.zeros(nf)
            for i in np.unique(fr):  # only the shape is taken from the depth model, not how far away it is
                mid[i] = np.median(d[fr == i])
            d = d - mid[fr]
            wd = 1 / tol**2 / (1 + (d / tol / 2) ** 2)
            row = rc[o, 2] / z[o, None]
            j1 = np.concatenate([-np.einsum("ni,nij->nj", row, _cross(a[o])), row], 1)
            j2 = np.einsum("ni,nij->nj", row, p.r[fr])
            hf += _sum(fr, wd[:, None, None] * j1[:, :, None] * j1[:, None], nf)
            gf += _sum(fr, (wd * d)[:, None] * j1, nf)
            hx += _sum(s.point[o], wd[:, None, None] * j2[:, :, None] * j2[:, None], nx)
            gx += _sum(s.point[o], (wd * d)[:, None] * j2, nx)
            hfx[o] += wd[:, None, None] * j1[:, :, None] * j2[:, None]
            cost += float((wd * d * d).sum())
        if k.level and k.upright is not None:  # it stays as upright as it stands
            u = p.r @ k.upright
            j = np.zeros((nf, 2, 6))
            j[:, :, :3] = -_cross(u)[:, :2]
            hf += np.einsum("nki,nkj->nij", j, j) / k.level**2
            gf += np.einsum("nki,nk->ni", j, u[:, :2]) / k.level**2
            cost += float((u[:, :2] ** 2).sum() / k.level**2)
        near = np.median(np.linalg.norm(p.t - s.eye, axis=1)) / np.median(s.f)  # one pixel at the object
        if k.ground is not None:
            step = 4 * near
            here = k.ground(p.t[:, :2])
            slope = np.stack([(k.ground(p.t[:, :2] + d) - here) / step for d in ([step, 0], [0, step])], 1)
            slope = np.clip(slope, -0.5, 0.5)
            j = np.concatenate([np.zeros((nf, 3)), -slope, np.ones((nf, 1))], 1)
            d = (p.t[:, 2] - here - k.height) / near
            wg = 1 / (1 + (d / 3) ** 2)
            hf += (wg / near**2)[:, None, None] * j[:, :, None] * j[:, None]
            gf += (wg * d / near)[:, None] * j
            cost += float((wg * d * d).sum())
        # Calm movement: neighbours in time change their speed only a little.
        hs, gs, c = _calm(p, near * k.calm, k.calm * near / max(_reach(p), 1e-9))
        cost += c
        hf[:, range(6), range(6)] *= 1 + damp
        hx[:, range(3), range(3)] *= 1 + damp
        hx[:, range(3), range(3)] += 1e-9 + 1e-6 * np.trace(hx, axis1=1, axis2=2)[:, None] + ~seen[:, None]
        big = _diagonal(hf) + hs + 1e-9 * identity(6 * nf)
        g = gf.ravel() + gs
        if k.points:
            inv = np.linalg.inv(hx)
            cross = _blocks(s.frame, s.point, hfx, nf, nx)
            ci = cross @ bsr_matrix((inv, np.arange(nx), np.arange(nx + 1)), shape=(3 * nx, 3 * nx))
            if cross.shape[0] * cross.shape[1] < 5e7:  # dense is much faster as long as it fits
                big = big.toarray() - ci.toarray() @ cross.toarray().T
            else:
                big = csc_matrix(big - ci @ cross.T)
            g = g - ci @ gx.ravel()
        try:
            df = -cho_solve(cho_factor(big, overwrite_a=True), g) if isinstance(big, np.ndarray) else -splu(csc_matrix(big)).solve(g)
        except (RuntimeError, np.linalg.LinAlgError):
            damp *= 10
            continue
        dx = -(np.einsum("nij,nj->ni", inv, gx + (cross.T @ df).reshape(-1, 3))) if k.points else np.zeros_like(p.x)
        if last is not None and cost > last[0] * 1.0005 and it < rounds - 1:  # worse than before: back, with smaller steps
            p, damp = Path(last[1].r.copy(), last[1].t.copy(), last[1].x.copy()), damp * 8
            last = (last[0] * 1.02, last[1])
            continue
        last = (cost, Path(p.r.copy(), p.t.copy(), p.x.copy()))
        damp = max(damp / 4, 1e-7)
        df = df.reshape(-1, 6)
        turn = np.clip(df[:, :3], -0.3, 0.3)
        p.r = rotvec_to_matrix(turn) @ p.r
        p.t = p.t + df[:, 3:]
        p.x = p.x + dx
        if it > 3 and np.abs(turn).max() < 1e-6 and np.abs(df[:, 3:]).max() < 1e-3 * near:
            break
    return p


def _diagonal(m: np.ndarray):
    n = len(m)
    return csc_matrix(bsr_matrix((m, np.arange(n), np.arange(n + 1)), shape=(m.shape[1] * n, m.shape[2] * n)))


def _reach(p: Path) -> float:
    return float(np.median(np.linalg.norm(p.x - np.median(p.x, axis=0), axis=1))) if len(p.x) else 1.0


def _cross(v: np.ndarray) -> np.ndarray:
    o = np.zeros((len(v), 3, 3))
    o[:, 0, 1], o[:, 0, 2], o[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    return o - o.transpose(0, 2, 1)


def _sum(i: np.ndarray, v: np.ndarray, n: int) -> np.ndarray:
    m = coo_matrix((np.ones(len(i)), (i, np.arange(len(i)))), (n, len(i))).tocsr()
    return (m @ v.reshape(len(v), -1)).reshape(n, *v.shape[1:])


def _blocks(i: np.ndarray, j: np.ndarray, v: np.ndarray, n: int, m: int):
    r = (6 * i[:, None, None] + np.arange(6)[None, :, None]) + np.zeros((1, 1, 3), int)
    c = (3 * j[:, None, None] + np.arange(3)[None, None]) + np.zeros((1, 6, 1), int)
    return coo_matrix((v.ravel(), (np.broadcast_to(r, v.shape).ravel(), np.broadcast_to(c, v.shape).ravel())), (6 * n, 3 * m)).tocsr()


def _calm(p: Path, shift: float, turn: float):
    """Second differences of place and turn over time, as normal equations. A sudden start or stop is allowed."""
    n = len(p.r)
    if n < 3:
        return csc_matrix((6 * n, 6 * n)), np.zeros(6 * n), 0.0
    step = rotvec(p.r[1:] @ p.r[:-1].transpose(0, 2, 1))
    a = np.concatenate([(step[1:] - step[:-1]) / turn, (p.t[2:] - 2 * p.t[1:-1] + p.t[:-2]) / shift], 1)
    size = np.stack([np.linalg.norm(a[:, :3], axis=1), np.linalg.norm(a[:, 3:], axis=1)], 1)
    w = np.repeat(1 / (1 + (size / 3) ** 2), 3, 1)
    unit = np.r_[[1 / turn] * 3, [1 / shift] * 3]
    m = np.arange(n - 2)
    row = (6 * m[:, None] + np.arange(6)).ravel()
    parts = [coo_matrix((np.tile(unit * c, n - 2), (row, (6 * (m + o)[:, None] + np.arange(6)).ravel())), (6 * (n - 2), 6 * n)) for o, c in ((0, 1), (1, -2), (2, 1))]
    d = (parts[0] + parts[1] + parts[2]).tocsr()
    dw = d.multiply(w.ravel()[:, None]).tocsr()
    return (d.T @ dw).tocsc(), dw.T @ a.ravel(), float((np.log1p((size / 3) ** 2) * 9).sum())


def begin(s: Shot, nf: int, nx: int, distance: Callable[[int, np.ndarray], np.ndarray], depth_frames: np.ndarray) -> Path | None:
    """A first path: distances from the depth model at the frame that shows most, then from frame to frame by what is known already."""
    of = [np.flatnonzero(s.frame == i) for i in range(nf)]
    length = np.bincount(s.point, minlength=nx)
    score = [length[s.point[of[i]]].sum() for i in depth_frames]
    if not len(depth_frames) or max(score) == 0:
        return None
    start = int(depth_frames[int(np.argmax(score))])
    x = np.full((nx, 3), np.nan)
    r, t = np.tile(np.eye(3), (nf, 1, 1)), np.zeros((nf, 3))
    known = np.zeros(nf, bool)
    deep = set(depth_frames.tolist())

    def lift(i: int) -> None:
        o = of[i]
        new = o[~np.isfinite(x[s.point[o], 0])]
        if not len(new):
            return
        z = distance(i, s.n[new])
        old = o[np.isfinite(x[s.point[o], 0])]
        if len(old) >= 6:  # the same size as what is known
            c = (x[s.point[old]] @ r[i].T + t[i]) @ s.r[i].T + s.t[i]
            z = z * np.median(c[:, 2] / distance(i, s.n[old]))
        ok = np.isfinite(z) & (z > 0)
        q = np.concatenate([s.n[new[ok]], np.ones((ok.sum(), 1))], 1) * z[ok, None]
        x[s.point[new[ok]]] = ((q - s.t[i]) @ s.r[i] - t[i]) @ r[i]

    z = distance(start, s.n[of[start]])
    q = np.concatenate([s.n[of[start]], np.ones((len(z), 1))], 1) * z[:, None]
    t[start] = np.nanmedian((q - s.t[start]) @ s.r[start], axis=0)
    known[start] = True
    lift(start)
    for order in (range(start + 1, nf), range(start - 1, -1, -1)):
        prev = start
        for i in order:
            o = of[i][np.isfinite(x[s.point[of[i]], 0])]
            r[i], t[i] = r[prev], t[prev]
            if len(o) >= 5:
                rc, tc = s.r[i] @ r[prev], s.r[i] @ t[prev] + s.t[i]
                rv, tv = cv2.Rodrigues(rc)[0], tc.reshape(3, 1).copy()
                p3, p2 = x[s.point[o]], s.n[o]
                off = np.linalg.norm(cv2.projectPoints(p3, rv, tv, np.eye(3), None)[0][:, 0] - p2, axis=1)
                keep = off <= max(np.median(off) * 3, 1.5 / s.f[i])
                if keep.sum() >= 5:
                    for _ in range(3):
                        rv, tv = cv2.solvePnPRefineLM(p3[keep], p2[keep], np.eye(3), None, rv, tv)
                        off = np.linalg.norm(cv2.projectPoints(p3, rv, tv, np.eye(3), None)[0][:, 0] - p2, axis=1)
                        near = off <= max(2.5 * np.median(off), 1.0 / s.f[i])
                        if near.sum() < 5:
                            break
                        keep = near
                    m = cv2.Rodrigues(rv)[0]
                    r[i], t[i] = s.r[i].T @ m, (tv.ravel() - s.t[i]) @ s.r[i]
                    known[i] = True
            if i in deep and (known[i] or len(o) == 0):
                lift(i)
            prev = i
    if known.sum() < 3:
        return None
    return Path(r, t, x)


def rescale(s: Shot, p: Path, by: float) -> Path:
    """The same picture from an object that is larger and farther away by this factor."""
    return Path(p.r, s.eye + by * (p.t - s.eye), p.x * by)


def steady(s: Shot, p: Path) -> tuple[float, float]:
    """The size at which the object moves most calmly, and how uncertain that is. With a wrong size it copies the camera's own movement."""
    d = p.t - s.eye
    ks = np.exp(np.linspace(np.log(0.5), np.log(2.0), 241))
    near = np.median(np.linalg.norm(d, axis=1)) / np.median(s.f)
    gap = 2 if len(d) < 60 else 4
    cost = []
    for k in ks:
        t = s.eye + k * d
        v = np.linalg.norm(t[gap:] - t[:-gap], axis=1) / near / k
        a = np.linalg.norm(t[2 * gap:] - 2 * t[gap:-gap] + t[:-2 * gap], axis=1) / near / k
        cost.append(np.log1p((a / 2) ** 2).sum() + 0.3 * np.log1p((v / 2) ** 2).sum())
    cost = np.array(cost) / gap
    i = int(np.argmin(cost))
    good = np.flatnonzero(cost < cost[i] + 2.0)
    return float(ks[i]), float(np.log(ks[good[-1]] / ks[good[0]]) / 2 + 0.003)


def still(s: Shot, p: Path) -> list[tuple[int, int]]:
    """Stretches of frames, first and last included, in which one single place explains the picture as well as the path does."""
    from scipy.spatial.transform import Rotation
    n, span = len(p.t), 10
    if n < span:
        return []
    order = np.argsort(s.frame, kind="stable")
    start = np.searchsorted(s.frame[order], np.arange(n + 1))
    e = errors(s, p)
    own = np.array([np.median(e[order[start[i]:start[i + 1]]]) if start[i + 1] > start[i] else np.nan for i in range(n)])
    scale = float(np.median(s.f)) / 1600
    allow = 0.45 * max(1.0, scale)

    def off(i: int, r: np.ndarray, t: np.ndarray) -> float:
        """How many pixels worse frame i gets with this place."""
        o = order[start[i]:start[i + 1]]
        if not len(o):
            return 0.0
        q = (p.x[s.point[o]] @ r.T + t) @ s.r[i].T + s.t[i]
        return float(np.median(np.linalg.norm((q[:, :2] / q[:, 2:] - s.n[o]) * s.f[i], axis=1)) - own[i])

    def mean(a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        return Rotation.from_matrix(p.r[a:b + 1]).mean().as_matrix(), np.median(p.t[a:b + 1], axis=0)

    out, i = [], 0
    while i + span <= n:
        m = mean(i, i + span - 1)
        if max(off(k, *m) for k in (i, i + span // 2, i + span - 1)) > allow / 2:
            i += 1
            continue
        a, b = i, i + span - 1
        while b + 1 < n and off(b + 1, *m) < allow and off(a, *m) < allow:
            b += 1
            if b < a + 60 or b % 8 == 0:
                m = mean(a, b)
        if out and a - out[-1][1] <= 2:  # a tiny slip of the measurement, not a movement
            c = out[-1][0]
            m = mean(c, b)
            if max(off(k, *m) for k in np.linspace(c, b, 9).astype(int)) < 2.2 * allow:
                a = out.pop()[0]
        out.append((a, b))
        i = b + 1
    return out


def rest(s: Shot, p: Path) -> Path:
    """An object that stands still gets exactly one place."""
    r, t = p.r.copy(), p.t.copy()
    from scipy.spatial.transform import Rotation
    for a, b in still(s, p):
        q = Rotation.from_matrix(p.r[a:b + 1]).mean().as_matrix()
        m = np.median(p.t[a:b + 1], axis=0)
        for i in range(len(t)):  # the movement before and after flows into it within a few frames
            d = max(a - i, i - b, 0)
            if d < 5:
                k = 1 - d / 5
                k = k * k * (3 - 2 * k)
                if d == 0:
                    r[i], t[i] = q, m
                else:
                    e = a if i < a else b
                    turn = rotvec((q @ p.r[e].T)[None])[0]
                    r[i] = rotvec_to_matrix((k * turn)[None])[0] @ r[i]
                    t[i] = t[i] + k * (m - p.t[e])
    return Path(r, t, p.x)
