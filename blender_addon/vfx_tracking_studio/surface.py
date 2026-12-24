# SPDX-License-Identifier: GPL-3.0-or-later
"""Where is the real surface under a click? Answers from the tracked points around it. Plain numpy, so it is easy to test."""

import numpy as np

UP = np.array([0.0, 0.0, 1.0])
NEAR, REACH = 40, 0.2  # how many points around the click are looked at, and how far away in the picture
SOFT, POWER = 0.02, 2.0  # how much closer points count more
# How a surface is chosen (measured on many clicks in shots with a known scene; the result hardly depends on the exact values):
ENCLOSED = 2.0  # bonus when its points lie all around the click
FLOOR = 0.7  # the known floor is found without points, so its points count less
FRONT = 0.6  # a nearer surface around the click wins from this share of the best score, because it hides what is behind
SURE = 0.35  # another surface with this share of the score makes the answer unsure


def _surrounded(xy):
    """Whether points around (0, 0) enclose it: no gap between their directions reaches half a turn."""
    if len(xy) < 3:
        return False
    a = np.sort(np.arctan2(xy[:, 1], xy[:, 0]))
    return np.diff(np.r_[a, a[0] + 2 * np.pi]).max() < 0.97 * np.pi


def _planes(q, t, weight, o, d, most=5):
    """The planes among points near the ray, strongest first, as (normal toward the viewer, distance along the ray, inliers)."""
    rng = np.random.default_rng(0)
    left, out = np.ones(len(q), bool), []
    while left.sum() >= 4 and len(out) < most:
        k = np.flatnonzero(left)
        tri = np.stack([rng.choice(k, 3, replace=False, p=weight[k] / weight[k].sum()) for _ in range(250)])
        n = np.cross(q[tri[:, 1]] - q[tri[:, 0]], q[tri[:, 2]] - q[tri[:, 0]])
        size = np.linalg.norm(n, axis=1)
        n = n / np.maximum(size, 1e-12)[:, None]
        facing = n @ d
        ok = (size > 1e-12) & (np.abs(facing) > 0.1)  # seen edge-on, the depth would be a guess
        s = np.einsum("ij,ij->i", q[tri[:, 0]] - o, n) / np.where(ok, facing, 1.0)
        ok &= (s > 0.7 * t.min()) & (s < 1.3 * t.max())
        if not ok.any():
            break
        n, a = n[ok], q[tri[ok, 0]]
        off = np.abs(np.einsum("ijk,ik->ij", q[None] - a[:, None], n)) / t
        # Exact fits count more, so that points of a neighbouring surface cannot tilt the plane.
        score = (np.where(left, weight, 0) * np.clip(1 - (off / 0.006) ** 2, 0, None)).sum(1)
        b = int(score.argmax())
        n, on = n[b], (off[b] < 0.006) & left
        for _ in range(4):
            if on.sum() < 4:
                break
            c = np.average(q[on], axis=0, weights=weight[on])
            n = np.linalg.svd((q[on] - c) * np.sqrt(weight[on])[:, None], full_matrices=False)[2][2]
            r = np.abs((q - c) @ n) / t
            on = left & (r < np.clip(3 * 1.48 * np.median(r[on]), 0.004, 0.006))
        if on.sum() < 4 or abs(n @ d) < 0.1:
            left[tri[ok][b]] = False
            most -= 1
            continue
        s = float((c - o) @ n / (n @ d))
        left &= ~on
        if s > 0:
            out.append((n if n @ d < 0 else -n, s, on))
    return out


def surface_at(points, origin, direction, floor=False):
    """First real surface along a ray.

    points is (N, 3), floor says that Z = 0 is a floor found in the footage. Returns (position, normal, kind, sure) with kind
    "floor", "surface" or "point", or None when no tracked point is near the ray. sure is False when another surface at another
    distance is almost as likely, as happens right beside an edge.
    """
    p = np.asarray(points, float).reshape(-1, 3)
    o = np.asarray(origin, float)
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    v = p - o
    t = v @ d
    ahead = t > 1e-6
    p, v, t = p[ahead], v[ahead], t[ahead]
    side = np.cross(d, UP if abs(d[2]) < 0.9 else [1.0, 0, 0])
    side /= np.linalg.norm(side)
    seen = np.stack([v @ side, v @ np.cross(side, d)], 1) / t[:, None]  # place in the picture, seen from the click
    angle = np.linalg.norm(seen, axis=1)
    near = np.argsort(angle)[:NEAR]
    near = near[angle[near] < REACH]
    q, tq, seen, angle = p[near], t[near], seen[near], angle[near]
    down = -o[2] / d[2] if floor and d[2] < -1e-3 and o[2] > 0 else None
    weight = 1 / (angle + SOFT) ** POWER
    found, rest = [], np.ones(len(q), bool)  # (score, distance, normal, kind, encloses the click)

    def rate(on):
        xy = seen[on]
        w = weight[on].sum()
        around = _surrounded(xy[np.argsort(angle[on])[:12]])
        return w * (ENCLOSED if around else 1.0), around

    if down is not None:
        # The known floor. Real ground is not perfectly flat, so its height is taken from the points around the click.
        on = np.abs(q[:, 2]) < 0.012 * tq
        s, local = down, on & (angle < 0.07)
        if local.sum() >= 5 and _surrounded(seen[local]):
            z = float(np.median(q[local, 2]))
            if abs(z) > 0.002 * down:
                s = (z - o[2]) / d[2]
        exact = np.abs(q[:, 2]) < 0.004 * tq
        score, around = rate(on)
        found.append((score * FLOOR + 1e-9, s, UP.copy(), "floor", around))
        rest = ~exact
    if rest.sum() >= 4:
        k = np.flatnonzero(rest)
        for n, s, on in _planes(q[k], tq[k], weight[k], o, d):
            if down is not None and s > 0.985 * down:  # beneath the floor, or the floor itself
                continue
            score, around = rate(k[on])
            found.append((score, s, _level(n), "surface", around))
    if len(near) == 0 and not found:
        return None
    found.sort(key=lambda x: -x[0])
    explained = found[0][0] / weight.sum() if found and len(near) else 1.0
    close = np.arange(min(7, len(q)))
    bush = down is not None and len(close) == 7 and found[0][3] == "floor" and _surrounded(seen[close][(q[close, 2] > 0.012 * tq[close]) & (tq[close] < 0.985 * down)])
    if bush and ((q[close, 2] > 0.012 * tq[close]) & (tq[close] < 0.985 * down)).sum() >= 5:  # a tree or a bush: no plane, but certainly not the floor
        k = close[(q[close, 2] > 0.012 * tq[close]) & (tq[close] < 0.985 * down)]
        return o + np.median(tq[k]) * d, UP.copy(), "point", False
    if not found or (down is None and explained < 0.35):
        return o + tq[0] * d, UP.copy(), "point", False  # no clear plane: take the depth of the closest point
    best = found[0]
    # A surface whose points enclose the click hides everything behind it.
    front = [x for x in found if x[4] and x[0] > FRONT * best[0] and x[1] < 0.985 * best[1]]
    if front:
        best = min(front, key=lambda x: x[1])
    sure = all(x is best or x[0] < SURE * best[0] or abs(x[1] / best[1] - 1) < 0.01 for x in found)
    return o + best[1] * d, best[2], best[3], bool(sure)


def _level(n):
    return UP.copy() if n @ UP > 0.97 else n


def rest_on(corners, position, normal):
    """How far to move an object, given its bounding box corners, so that it stands on the surface with its middle at position."""
    c = np.asarray(corners, float)
    n = np.asarray(normal, float)
    n = UP if n @ UP > 0.8 else n
    middle = (c.min(0) + c.max(0)) / 2
    along = position - middle
    along = along - (along @ n) * n
    return along - ((c + along - position) @ n).min() * n
