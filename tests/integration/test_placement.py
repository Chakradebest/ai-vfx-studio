"""Click placement on solved footage: many spots on every surface, so that the result does not hang on one lucky click."""

import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from studio.core.transforms import apply_similarity
from studio.diagnostics.synthetic import render
from studio.reconstruction.alignment import auto_align
from tests.fixtures.clips import OUT, run

spec = importlib.util.spec_from_file_location("surface", Path(__file__).parents[2] / "blender_addon/vfx_tracking_studio/surface.py")
surface = importlib.util.module_from_spec(spec)
spec.loader.exec_module(surface)


def pixel(k, q):
    return np.array([k.fx * q[0] / q[2] + k.cx, k.fy * q[1] / q[2] + k.cy])


@pytest.mark.parametrize("kind,focal", [("walk", 820), ("dolly", 700)])
def test_objects_placed_anywhere_stay_put(tmp_path, kind, focal):
    s, sc, _, _ = run(tmp_path, kind, 60, focal)
    a, info = auto_align(s.r, s.centers, s.xyz, np.ones(len(s.xyz)))
    points = apply_similarity(a, s.xyz)
    rot = a[:3, :3] / np.cbrt(np.linalg.det(a[:3, :3]))
    eyes, r = s.centers @ a[:3, :3].T + a[:3, 3], s.r @ rot.T
    m, rng, slips = 30, np.random.default_rng(5), []
    _, depth, which = render(sc, m, False)
    for j in range(len(sc.quads)):
        mask = (which == j).astype(np.uint8)
        mask[:20], mask[-20:], mask[:, :20], mask[:, -20:] = 0, 0, 0, 0
        ys, xs = np.nonzero(cv2.distanceTransform(mask, cv2.DIST_L2, 5) >= 25)  # not on an edge, as the button asks
        for i in rng.integers(len(xs), size=60) if len(xs) else []:
            u, v = xs[i] + 0.5, ys[i] + 0.5
            k, e = sc.k, s.intrinsics(m)
            spot = sc.r_wc[m].T @ (np.array([(u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.0]) * depth[ys[i], xs[i]] - sc.t_wc[m])
            hit = surface.surface_at(points, eyes[m], r[m].T @ np.array([(u - e.cx) / e.fx, (v - e.cy) / e.fy, 1.0]), info["ground"])
            assert hit is not None
            worst = 0.0
            for f in range(0, 60, 6):
                want = pixel(k, sc.r_wc[f] @ spot + sc.t_wc[f])
                if 0 < want[0] < 960 and 0 < want[1] < 540:
                    worst = max(worst, float(np.hypot(*(want - pixel(s.intrinsics(f), r[f] @ (hit[0] - eyes[f]))))))
            slips.append((worst, hit[3]))
    e = np.array(slips, float)
    r = {"shot": f"{kind}_{focal}", "clicks": len(e), "median_px": round(float(np.median(e[:, 0])), 3), "over_2px": round(float((e[:, 0] > 2).mean()), 4),
         "sure": round(float(e[:, 1].mean()), 3), "sure_but_over_2px": round(float((e[e[:, 1] > 0, 0] > 2).mean()), 4)}
    with open(OUT / "placement.jsonl", "a") as h:
        h.write(json.dumps(r) + "\n")
    assert len(e) >= 180 and np.median(e[:, 0]) < 0.6, r
    assert (e[:, 0] > 2).mean() < 0.03 and (e[e[:, 1] > 0, 0] > 2).mean() < 0.015, r
