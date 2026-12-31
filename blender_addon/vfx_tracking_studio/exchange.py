"""Scene exchange manifest: versioning, validation, migration.

This file uses only the standard library. ``scripts/build_addon.py`` copies it unchanged into the
Blender add-on, so the application and the add-on always apply exactly the same rules.
"""

import json
import math
import os
import re

SCHEMA = "vfx-tracking-studio/scene"
SCHEMA_VERSION = "1.1"
MANIFEST_NAME = "scene.json"
LINK_NAME = "studio.json"  # which project the export came from, for asking the studio on this computer to do more
MAX_MANIFEST_BYTES = 16 * 1024 * 1024

CONVENTIONS = {
    "world": "right-handed, Z up",
    "camera": "Blender camera: x right, y up, looks along -Z",
    "matrix": "matrix_world is camera-to-world, 4x4, row-major, acts on column vectors",
    "pixel": "origin at the top-left corner of the image, x right, y down, first pixel center at (0.5, 0.5)",
    "depth": "distance along the camera viewing axis in scene units, not along the ray",
    "angle": "radians",
    "frame": "export frame 1 is the first frame of the exported range unless frame_start says otherwise",
}

DEPTH_MODES = ("front", "distance")
PLATE_KINDS = ("movie", "sequence")


class ManifestError(ValueError):
    """The manifest cannot be used. ``problems`` lists every reason."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems))


def _version(text):
    m = re.fullmatch(r"(\d{1,4})\.(\d{1,4})", str(text))
    if not m:
        raise ManifestError(["schema_version %r is not of the form MAJOR.MINOR" % (text,)])
    return int(m.group(1)), int(m.group(2))


def _migrate_1_0(d):
    # 1.0 had one global "units" string and no per-layer distance file.
    d = dict(d)
    scene = dict(d.get("scene", {}))
    scene.setdefault("metric", d.pop("units", "scene") == "meters")
    d["scene"] = scene
    d["masks"] = [dict(m, depth_mode=m.get("depth_mode", "front")) for m in d.get("masks", [])]
    d["schema_version"] = "1.1"
    return d


MIGRATIONS = {"1.0": _migrate_1_0}


def migrate(d):
    """Bring an older manifest up to SCHEMA_VERSION. Newer major versions are refused."""
    if not isinstance(d, dict):
        raise ManifestError(["the manifest must be a JSON object"])
    if d.get("schema") != SCHEMA:
        raise ManifestError(["this is not a VFX Tracking Studio scene (schema is %r)" % (d.get("schema"),)])
    cur = _version(SCHEMA_VERSION)
    ver = _version(d.get("schema_version"))
    if ver[0] > cur[0]:
        raise ManifestError(["the scene uses format %s and this version reads up to %s. Update the add-on."
                             % (d["schema_version"], SCHEMA_VERSION)])
    while _version(d["schema_version"]) < cur:
        step = MIGRATIONS.get(d["schema_version"])
        if step is None:
            raise ManifestError(["no migration from format %s" % d["schema_version"]])
        d = step(d)
    return d


def safe_join(root, rel):
    """Join a manifest path to the export folder, refusing anything that leaves it."""
    if not isinstance(rel, str) or not rel or "\x00" in rel:
        raise ManifestError(["empty or invalid path"])
    norm = rel.replace("\\", "/")
    if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm) or ".." in norm.split("/"):
        raise ManifestError(["path %r must stay inside the export folder" % rel])
    full = os.path.realpath(os.path.join(root, *norm.split("/")))
    base = os.path.realpath(root)
    if os.path.commonpath([full, base]) != base:
        raise ManifestError(["path %r leaves the export folder" % rel])
    return full


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate(d, root=None):
    """Return a list of problems. Empty means the manifest is usable.

    With ``root`` the referenced files must also exist.
    """
    p = []

    def need(obj, path, key, check, what):
        v = obj.get(key) if isinstance(obj, dict) else None
        if not check(v):
            p.append("%s.%s must be %s" % (path, key, what))
            return None
        return v

    def file_ref(rel, label):
        try:
            full = safe_join(root or ".", rel)
        except ManifestError as e:
            p.append("%s: %s" % (label, e))
            return
        if root and not os.path.exists(full):
            p.append("%s: file %s is missing" % (label, rel))

    def pattern_ref(pat, label, first, count):
        if not isinstance(pat, str) or pat.count("{frame:06d}") != 1:
            p.append("%s must contain {frame:06d} exactly once" % label)
            return
        file_ref(pat.replace("{frame:06d}", "%06d" % first), label)
        if count > 1:
            file_ref(pat.replace("{frame:06d}", "%06d" % (first + count - 1)), label)

    posint = lambda v: isinstance(v, int) and not isinstance(v, bool) and v > 0  # noqa: E731
    text = lambda v: isinstance(v, str) and 0 < len(v) <= 1024  # noqa: E731

    if d.get("schema") != SCHEMA:
        p.append("schema must be %r" % SCHEMA)
    if d.get("schema_version") != SCHEMA_VERSION:
        p.append("schema_version must be %s after migration" % SCHEMA_VERSION)
    need(d.get("project"), "project", "id", text, "a string")
    need(d.get("project"), "project", "name", text, "a string")

    t = d.get("timing")
    count = need(t, "timing", "frame_count", lambda v: posint(v) and v <= 5_000_000, "a positive integer")
    start = need(t, "timing", "frame_start", lambda v: isinstance(v, int) and abs(v) < 1_000_000, "an integer")
    need(t, "timing", "fps_num", posint, "a positive integer")
    need(t, "timing", "fps_den", posint, "a positive integer")
    count, start = count or 1, 1 if start is None else start
    if isinstance(t, dict) and "frame_map" in t:
        file_ref(t["frame_map"], "timing.frame_map")

    c = d.get("camera")
    for k in ("width", "height"):
        need(c, "camera", k, lambda v: posint(v) and v <= 65536, "a pixel count")
    for k in ("fx", "fy", "lens_mm", "sensor_width_mm", "pixel_aspect_x", "pixel_aspect_y"):
        need(c, "camera", k, lambda v: _num(v) and v > 0, "a positive number")
    for k in ("cx", "cy", "shift_x", "shift_y"):
        need(c, "camera", k, _num, "a number")
    if isinstance(c, dict):
        file_ref(c.get("file"), "camera.file")

    if isinstance(d.get("scene"), dict):
        need(d["scene"], "scene", "metric", lambda v: isinstance(v, bool), "true or false")
        need(d["scene"], "scene", "typical_distance", lambda v: _num(v) and v > 0, "a positive number")
    else:
        p.append("scene is missing")

    if d.get("points"):
        file_ref(d["points"].get("file"), "points.file")
    plate = d.get("plate")
    if plate:
        need(plate, "plate", "kind", lambda v: v in PLATE_KINDS, "one of %s" % (PLATE_KINDS,))
        if plate.get("kind") == "sequence":
            pattern_ref(plate.get("path"), "plate.path", start, count)
        elif plate.get("external"):
            if not text(plate.get("path")):
                p.append("plate.path must be a path")
        else:
            file_ref(plate.get("path"), "plate.path")

    ids = set()
    for i, m in enumerate(d.get("masks") or []):
        label = "masks[%d]" % i
        mid = need(m, label, "id", lambda v: text(v) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", v), "a short identifier")
        if mid in ids:
            p.append("%s.id %r is used twice" % (label, mid))
        ids.add(mid)
        need(m, label, "name", text, "a string")
        mode = need(m, label, "depth_mode", lambda v: v in DEPTH_MODES, "one of %s" % (DEPTH_MODES,))
        if mode == "distance":
            file_ref(m.get("distance_file"), label + ".distance_file")
            if m.get("distance_map"):
                pattern_ref(m["distance_map"].get("pattern"), label + ".distance_map.pattern", start, count)
        pattern_ref(m.get("pattern"), label + ".pattern", start, count)
        if m.get("solid"):
            file_ref(m["solid"], label + ".solid")
    if d.get("depth"):
        pattern_ref(d["depth"].get("pattern"), "depth.pattern", start, count)
    for i, o in enumerate(d.get("occluders") or []):
        file_ref(o.get("file"), "occluders[%d].file" % i)
        need(o, "occluders[%d]" % i, "name", text, "a string")
    if d.get("model"):
        for k in ("file", "objects", "stills"):
            file_ref(d["model"].get(k), "model.%s" % k)
    for i, m in enumerate(d.get("moves") or []):
        label = "moves[%d]" % i
        need(m, label, "id", lambda v: text(v) and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", v), "a short identifier")
        need(m, label, "name", text, "a string")
        for f in ("path.npz", "shape.npz", "stills"):
            file_ref("%s/%s" % (m.get("folder"), f), label + ".folder")
    if d.get("light"):
        need(d["light"], "light", "to_sun", lambda v: isinstance(v, list) and len(v) == 3 and all(_num(x) for x in v), "a direction")
    return p


def load(path):
    """Read, migrate and validate a manifest. Returns (manifest, folder)."""
    if os.path.isdir(path):
        path = os.path.join(path, MANIFEST_NAME)
    if not os.path.isfile(path):
        raise ManifestError(["%s was not found" % path])
    if os.path.getsize(path) > MAX_MANIFEST_BYTES:
        raise ManifestError(["the manifest is larger than expected"])
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except (ValueError, UnicodeDecodeError) as e:
        raise ManifestError(["the manifest is not valid JSON: %s" % e]) from e
    d = migrate(d)
    root = os.path.dirname(os.path.abspath(path))
    problems = validate(d, root)
    if problems:
        raise ManifestError(problems)
    return d, root
