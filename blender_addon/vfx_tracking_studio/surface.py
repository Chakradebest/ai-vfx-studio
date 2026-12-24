# SPDX-License-Identifier: GPL-3.0-or-later
"""Where is the real surface under a click? Answers from the tracked points around it. Plain numpy, so it is easy to test."""

import numpy as np

UP = np.array([0.0, 0.0, 1.0])


def _surrounded(xy):
    """Whether points around (0, 0) enclose it: no gap between their directions reaches half a turn."""
    if len(xy) < 3:
        return False
    a = np.sort(np.arctan2(xy[:, 1], xy[:, 0]))
    return np.diff(np.r_[a, a[0] + 2 * np.pi]).max() < 0.97 * np.pi


def _plane(q, tq, weight, o, d):
    """Best plane through points near the ray, as (normal toward the viewer, distance along the ray, inliers, share of weight)."""
    if len(q) < 4:
        return None
    rng = np.random.default_rng(0)
    best, top = None, 0.0
    for _ in range(300):
        a, b, c = q[rng.choice(len(q), 3, replace=False)]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            continue
        n = n / ln
        facing = n @ d
        if abs(facing) < 0.12:  # seen edge-on, so the depth would be a guess
            continue
        s = (a - o) @ n / facing
        if not 0.7 * tq.min() < s < 1.3 * tq.max():
            continue
        on = np.abs((q - a) @ n) < 0.008 * s
        if weight[on].sum() > top:
            best, top = on, weight[on].sum()
    if best is None or best.sum() < 4:
        return None
    c = np.average(q[best], axis=0, weights=weight[best])
    n = np.linalg.svd((q[best] - c) * np.sqrt(weight[best])[:, None], full_matrices=False)[2][2]
    facing = n @ d
    if abs(facing) < 0.12:
        return None
    return (n if facing < 0 else -n), float((c - o) @ n / facing), best, top / weight.sum()


def surface_at(points, origin, direction, floor=False):
    """First real surface along a ray.

    points is (N, 3), floor says that Z = 0 is a floor found in the footage. Returns (position, normal, kind) with kind
    "floor", "surface" or "point", or None when no tracked point is near the ray.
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
    near = np.argsort(angle)[:24]
    near = near[angle[near] < 0.16]
    down = -o[2] / d[2] if floor and d[2] < -1e-3 and o[2] > 0 else None
    if down is not None:
        # The floor needs no points here. Something else is in the way only when its points enclose the click.
        raised = (p[near, 2] > 0.012 * t[near]) & (t[near] < 0.985 * down)
        front, level = near[raised], near[np.abs(p[near, 2]) < 0.012 * t[near]]
        found = _plane(p[front], t[front], 1 / (angle[front] + 0.012), o, d)
        if found and found[1] < 0.985 * down and _surrounded(seen[front][found[2]]):
            return o + found[1] * d, _level(found[0]), "surface"
        close = near[:7]
        if raised[:7].sum() >= 5 and _surrounded(seen[close][raised[:7]]):  # a tree or a bush: no plane, but certainly not the floor
            k = close[raised[:7]]
            return o + np.median(t[k]) * d, UP.copy(), "point"
        # Real ground is not perfectly flat, so its height is taken from the points around the click.
        local = level[angle[level] < 0.07]
        if len(local) >= 5 and _surrounded(seen[local]):
            z = float(np.median(p[local, 2]))
            if abs(z) > 0.002 * down:
                return o + (z - o[2]) / d[2] * d, UP.copy(), "floor"
        return o + down * d, UP.copy(), "floor"
    if len(near) == 0:
        return None
    near = near[:16]
    found = _plane(p[near], t[near], 1 / (angle[near] + 0.012), o, d)
    if found and found[3] > 0.45:
        return o + found[1] * d, _level(found[0]), "surface"
    # No clear plane: take the depth of the closest point.
    return o + t[near[0]] * d, UP.copy(), "point"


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
