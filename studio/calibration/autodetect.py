"""Finds out about the camera without asking: what the file states, what a drone recorded, and what the picture itself shows.

Three sources, best first: facts in the file (lens, exposure), the flight record of a drone (movement in meters, which gives the real
size of the scene), and an AI estimate of the lens from the picture. The estimate only helps where the camera solve cannot measure the
lens; a measured lens always wins. Positions are stored in meters from the first one. Coordinates are never kept.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

import numpy as np

from studio.core.transforms import umeyama
from studio.media.ffmpeg import run, tool

_NUM = r"(-?\d+(?:\.\d+)?)"


def _srt(info: dict) -> str:
    """The subtitle track in which many drones store their flight record."""
    if info["kind"] != "video":
        return ""
    r = run([tool("ffmpeg"), "-v", "error", "-i", info["path"], "-map", "0:s:0", "-f", "srt", "pipe:1"], timeout=60)
    return r.stdout.decode(errors="replace") if r.returncode == 0 else ""


def parse_record(text: str) -> dict | None:
    """Flight record as {"time", "track" (east, north, up in meters from the start), "iso", "aperture", "shutter", "focal_35mm"}."""
    t, lat, lon, up = [], [], [], []
    facts: dict = {}
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        clock = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->", block)
        if not clock:
            continue
        h, m, s, ms = (int(x) for x in clock.groups())
        for key, pattern in (("iso", rf"\biso\s*:?\s*{_NUM}"), ("aperture", rf"(?:\bF/|\bfnum\s*:\s*){_NUM}"), ("focal_35mm", rf"\bfocal_len\s*:\s*{_NUM}"),
                             ("shutter", rf"(?:\bSS\s+|\bshutter\s*:\s*1/){_NUM}")):
            if key not in facts and (q := re.search(pattern, block, re.I)):
                facts[key] = float(q[1])
        a = re.search(rf"\[\s*latitude\s*:\s*{_NUM}\s*\]\s*\[\s*long?t?itude\s*:\s*{_NUM}\s*\]", block, re.I)
        b = re.search(rf"\bGPS\s*\(\s*{_NUM}\s*,\s*{_NUM}\s*(?:,|\))", block)
        z = re.search(rf"\b(?:rel_alt\s*:\s*|H\s+){_NUM}", block)
        if not (a or b) or not z:
            continue
        la, lo = (float(a[1]), float(a[2])) if a else (float(b[2]), float(b[1]))
        if abs(la) < 1e-6 and abs(lo) < 1e-6 or abs(la) > 90:  # no satellite fix
            continue
        t.append(h * 3600 + m * 60 + s + ms / 1000), lat.append(la), lon.append(lo), up.append(float(z[1]))
    if facts.get("aperture", 0) > 64:  # some models write hundredths
        facts["aperture"] /= 100
    if facts.get("focal_35mm", 0) > 1200:
        facts["focal_35mm"] /= 10
    if len(t) < 2:
        return facts or None
    la, lo = np.array(lat), np.array(lon)
    r = 6371008.8
    track = np.stack([np.radians(lo - lo[0]) * r * np.cos(np.radians(la[0])), np.radians(la - la[0]) * r, np.array(up)], 1)
    keep = np.r_[True, np.diff(t) > 1e-3]
    return {**facts, "time": np.array(t)[keep], "track": track[keep], "place": (lat[0], lon[0])}


def sun_at(latitude: float, longitude: float, when: datetime) -> np.ndarray:
    """Direction to the sun as east, north, up. Good to a fraction of a degree."""
    n = (when - datetime(2000, 1, 1, 12, tzinfo=UTC)).total_seconds() / 86400
    mean, g = np.radians((280.460 + 0.9856474 * n) % 360), np.radians((357.528 + 0.9856003 * n) % 360)
    lam, tilt = mean + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g), np.radians(23.439 - 4e-7 * n)
    ra, dec = np.arctan2(np.cos(tilt) * np.sin(lam), np.cos(lam)), np.arcsin(np.sin(tilt) * np.sin(lam))
    hour = np.radians((18.697374558 + 24.06570982441908 * n) % 24 * 15 + longitude) - ra
    f = np.radians(latitude)
    up = np.arcsin(np.sin(f) * np.sin(dec) + np.cos(f) * np.cos(dec) * np.cos(hour))
    side = np.arctan2(-np.sin(hour) * np.cos(dec), np.cos(f) * np.sin(dec) - np.sin(f) * np.cos(dec) * np.cos(hour))
    return np.array([np.sin(side) * np.cos(up), np.cos(side) * np.cos(up), np.sin(up)])


def suns(info: dict, rec: dict) -> np.ndarray | None:
    """Where the sun stood when a drone filmed: first by the clock of the file, then for clocks that were set to a local time.

    Only these directions are kept, never the place.
    """
    if "place" not in rec or info["kind"] != "video":
        return None
    r = run([tool("ffprobe"), "-v", "error", "-show_entries", "format_tags=creation_time", "-of", "default=nw=1:nk=1", info["path"]], timeout=60)
    try:
        when = datetime.fromisoformat(r.stdout.decode(errors="replace").strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.year < 2008:  # the clock was never set
        return None
    when = when if when.tzinfo else when.replace(tzinfo=UTC)
    zone = -round(rec["place"][1] / 15)
    return np.array([sun_at(*rec["place"], when + timedelta(hours=h)) for h in (0, zone, zone - 1, zone + 1)])


def to_scene(centers: np.ndarray, times: np.ndarray, record: dict) -> np.ndarray | None:
    """Rotation from east, north, up to the scene, from the path of the camera in both."""
    fit = real_scale(centers, times, record)
    if fit is None:
        return None
    t = record["time"] + fit["lag"]
    on = (t >= times[0]) & (t <= times[-1])
    c = np.stack([np.interp(t[on], times, centers[:, k]) for k in range(3)], 1)
    a, b = c[:, :2] - c[:, :2].mean(0), record["track"][on][:, :2] - record["track"][on][:, :2].mean(0)
    # Both know what is up, so only the turn on the map is left.
    turn = np.arctan2((b[:, 0] * a[:, 1] - b[:, 1] * a[:, 0]).sum(), (a * b).sum())
    if min(np.linalg.norm(np.ptp(b, axis=0)), 1e9) < 8:
        return None
    k, s = np.cos(turn), np.sin(turn)
    return np.array([[k, -s, 0], [s, k, 0], [0, 0, 1.0]])


def lens(info: dict, pts, looks: int = 6) -> dict | None:
    """Focal length in pixels as an AI model reads it from the picture, and how much its answers differ."""
    from studio.ai.models import is_installed, model_path
    from studio.ai.runtime import Graph, available, trusted
    from studio.depth.estimator import prepare
    from studio.media.stream import FrameStream
    if not available() or not is_installed("depth-anything-3-small"):
        return None
    f = model_path("depth-anything-3-small") / "model.onnx"
    w, h = info["width"], info["height"]
    s = 518 / max(w, h)
    size = tuple(max(14, round(v * s / 14) * 14) for v in (w, h))
    one = {"batch_size": 1, "num_images": 1}
    x = prepare(np.random.default_rng(0).integers(0, 255, (1, 294, 518, 3), np.uint8))[None]
    g = trusted("depth-anything-3-small/model", f, {**one, "height": 294, "width": 518}, {"pixel_values": x}, close=0.2)
    if size != (518, 294):
        g = Graph(f, {**one, "height": size[1], "width": size[0]}, gpu=g.gpu is not None)
    out = []
    n = info["frame_count"]
    for k in np.unique(np.linspace(0, n - 1, looks + 2)[1:-1].astype(int)):
        _, img = next(iter(FrameStream(info, pts, int(k), int(k), 1, size, "rgb24")))
        out.append(float(g(pixel_values=prepare(img[None])[None])["intrinsics"][0, 0, 0, 0]) * w / size[0])
    v = np.array(out)
    mid = float(np.median(v))
    return {"focal_px": mid, "spread": float(np.percentile(v, 80) - np.percentile(v, 20)) / mid}


def detect(info: dict, pts) -> tuple[dict, dict | None]:
    """(facts for the project file, flight record or None)."""
    rec = parse_record(_srt(info)) or {}
    out = {k: rec[k] for k in ("iso", "aperture", "shutter", "focal_35mm") if rec.get(k)}
    if not info.get("focal_35mm") and out.get("focal_35mm"):
        info["focal_35mm"] = out["focal_35mm"]
    if not info.get("focal_35mm"):
        seen = lens(info, pts)
        if seen and seen["spread"] < 0.3 and 0.2 < seen["focal_px"] / max(info["width"], info["height"]) < 5:
            out["lens"] = seen
    track = {"time": rec["time"], "track": rec["track"]} if "time" in rec else None
    if track:
        if (s := suns(info, rec)) is not None:
            track["sun"] = s
        out["flight"] = {"seconds": float(np.ptp(track["time"])), "height_m": float(np.median(track["track"][:, 2])),
                         "path_m": float(np.linalg.norm(np.diff(track["track"], axis=0), axis=1).sum())}
    return out, track


def real_scale(centers: np.ndarray, times: np.ndarray, record: dict) -> dict | None:
    """How many meters one scene unit is, from the solved camera path and the flight record. None when the record cannot tell.

    Both paths are the same curve in different coordinates. The record lags behind by up to a few seconds, so the shift is searched too.
    """
    rt, track = record["time"], record["track"]
    if len(rt) < 5 or np.linalg.norm(np.ptp(track, axis=0)) < 8:  # satellites are only good to a few meters
        return None
    best = None
    for lag in np.arange(-3, 3.01, 0.25):
        t = rt + lag
        on = (t >= times[0]) & (t <= times[-1])
        if on.sum() < 5:
            continue
        c = np.stack([np.interp(t[on], times, centers[:, k]) for k in range(3)], 1)
        w = np.ones(on.sum(), bool)
        for _ in range(4):
            s, r, m = umeyama(c[w], track[on][w])
            e = np.linalg.norm(s * c @ r.T + m - track[on], axis=1)
            w = e <= max(1e-6, 2.5 * np.median(e))
            if w.sum() < 5:
                break
        err = float(np.median(e))
        if best is None or err < best[0]:
            best = err, float(s), float(np.linalg.norm(np.std(track[on], axis=0))), int(on.sum()), float(lag)
    if best is None or best[0] > 0.12 * best[2]:
        return None
    return {"scale": best[1], "error_m": best[0], "lag": best[4], "uncertainty": max(0.01, 2 * best[0] / best[2] / np.sqrt(max(1, best[3] / 6)))}
