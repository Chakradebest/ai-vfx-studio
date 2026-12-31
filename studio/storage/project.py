"""Project folder: ``<name>.vfxproj/project.json`` plus derived data.

    project.json      settings, layers, edits, solve list (this module)
    media/            frame index, thumbnails, proxy, optional copy of the source
    cache/<stage>/<key>/   results that can be recomputed
    solves/<id>/      camera solves
    masks/<layer>/    raw frames, corrections
    exports/          default export location

Source footage is referenced, never written to or deleted.
"""

from __future__ import annotations

import re
import shutil
import time
import uuid
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from studio import edition
from studio.core.errors import StudioError
from studio.storage.files import app_home, fingerprint, read_json, stable_hash, write_json

PROJECT_SCHEMA = "vfx-tracking-studio/project"
PROJECT_VERSION = 1
PROJECT_FILE = "project.json"
SUFFIX = ".vfxproj"

LAYER_COLORS = ["#E2B04A", "#5CCB8B", "#82B1FF", "#FF8A80", "#C9A2FF", "#6FD3D3", "#F2A6CE", "#B8C466"]


@dataclass
class MaskLayer:
    id: str
    name: str
    color: str
    visible: bool = True
    occluder: bool = True
    exclude_from_tracking: bool = False
    feather: float = 1.0
    expand: int = 0
    refine_edges: bool = False
    invert: bool = False
    depth_mode: str = "auto"  # auto: distance from solved points, front, manual
    manual_distance: float = 0.0
    prompts: dict = field(default_factory=dict)  # {"frame": {"points": [[x, y, label]], "box": [x0,y0,x1,y1]}}
    keyframes: list = field(default_factory=list)  # frames the user approved or painted
    engine: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> MaskLayer:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


DEFAULTS = {
    "range": None,  # [first, last] source frames, inclusive
    "tracking": {"preset": "balanced"},
    "camera": {"mode": "auto", "focal_mm": None, "sensor_width_mm": 36.0, "distortion": "auto",
               "refine_principal_point": False, "rolling_shutter": "auto"},
    "exclude_regions": [],  # [{"id", "polygon": [[x, y]...] in 0..1, "frames": null}]
    "track_edits": {"disabled": [], "added": []},
    "alignment": None,  # 4x4 similarity from solver world to scene world
    "scene": {"metric": False, "scale_note": ""},
    "solves": [],
    "active_solve": None,
    "layers": [],
    "depth": {"model": "depth-anything-v2-small", "active": None},
    "export": {"frame_start": 1, "plate": "auto", "include": ["camera", "points", "plate", "masks", "depth", "occluders", "model"]},
    "model": {"active": None},
    "shot": None,  # number of the shot, when this is one of several of a video, see jobs/shots.py
    "dropped_layers": [],  # deleted in the window; Blender must not bring them back
    "corrections": [],  # [{"frame", "box": [x0, y0, x1, y1] in 0..1, "kind": a name or null to look again}]
}


class Project:
    def __init__(self, root: Path, data: dict):
        self.root = Path(root).resolve()
        self.data = data

    # --- lifecycle ---------------------------------------------------------
    @classmethod
    def create(cls, folder: Path, name: str) -> Project:
        clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "Untitled"
        root = Path(folder) / f"{clean}{SUFFIX}"
        if root.exists():
            raise StudioError("project_exists", f"A project named “{clean}” already exists here.",
                              "Choose another name or open the existing project.")
        root.mkdir(parents=True)
        now = time.time()
        data = {"schema": PROJECT_SCHEMA, "version": PROJECT_VERSION, "id": uuid.uuid4().hex, "name": name,
                "created": now, "modified": now, "media": None, **deepcopy(DEFAULTS)}
        if edition.LIGHT:
            data["tracking"]["preset"] = "preview"
        p = cls(root, data)
        p.save()
        return p

    @classmethod
    def open(cls, path: Path) -> Project:
        path = Path(path)
        root = path.parent if path.name == PROJECT_FILE else path
        try:
            data = read_json(root / PROJECT_FILE)
        except ValueError as e:
            raise StudioError("project_damaged", "The project file is not readable.",
                              "Restore project.json from project.backup.json in the same folder.") from e
        if data is None:
            raise StudioError("project_missing", "No project was found in this folder.",
                              f"Choose a folder that ends in {SUFFIX}.")
        if not isinstance(data, dict) or data.get("schema") != PROJECT_SCHEMA:
            raise StudioError("project_invalid", "This folder is not a VFX Tracking Studio project.")
        if data.get("version", 0) > PROJECT_VERSION:
            raise StudioError("project_newer", "This project was made with a newer version of the studio.",
                              "Update the application to open it.")
        merged = deepcopy(DEFAULTS)
        for k, v in data.items():
            if isinstance(merged.get(k), dict) and isinstance(v, dict):
                merged[k].update(v)
            else:
                merged[k] = v
        return cls(root, merged)

    def save(self) -> None:
        self.data["modified"] = time.time()
        f = self.root / PROJECT_FILE
        if f.exists():
            shutil.copyfile(f, self.root / "project.backup.json")
        write_json(f, self.data)

    # --- simple accessors --------------------------------------------------
    @property
    def name(self) -> str:
        return self.data["name"]

    @property
    def media(self) -> dict | None:
        return self.data["media"]

    @property
    def frame_range(self) -> tuple[int, int]:
        n = (self.media or {}).get("frame_count") or 1
        r = self.data["range"]
        if not r:
            return 0, n - 1
        a = min(max(0, int(r[0])), n - 1)
        return a, min(max(a, int(r[1])), n - 1)

    def layers(self) -> list[MaskLayer]:
        return [MaskLayer.from_dict(d) for d in self.data["layers"]]

    def layer(self, layer_id: str) -> MaskLayer:
        for d in self.data["layers"]:
            if d["id"] == layer_id:
                return MaskLayer.from_dict(d)
        raise StudioError("layer_missing", "That mask layer no longer exists.")

    def put_layer(self, layer: MaskLayer) -> None:
        for i, d in enumerate(self.data["layers"]):
            if d["id"] == layer.id:
                self.data["layers"][i] = asdict(layer)
                return
        self.data["layers"].append(asdict(layer))

    def new_layer(self, name: str = "") -> MaskLayer:
        n = len(self.data["layers"])
        used = {d["color"] for d in self.data["layers"]}
        color = next((c for c in LAYER_COLORS if c not in used), LAYER_COLORS[n % len(LAYER_COLORS)])
        layer = MaskLayer(id=uuid.uuid4().hex[:10], name=name or f"Layer {n + 1}", color=color)
        self.put_layer(layer)
        return layer

    # --- locations ---------------------------------------------------------
    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def cache_dir(self, stage: str, key: str) -> Path:
        d = self.path("cache", stage, key)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def solve_dir(self, solve_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", solve_id):
            raise StudioError("bad_solve_id", "The solve reference in this project is invalid.")
        return self.path("solves", solve_id)

    def mask_dir(self, layer_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", layer_id):
            raise StudioError("bad_layer_id", "The mask layer reference in this project is invalid.")
        return self.path("masks", layer_id)

    # --- media -------------------------------------------------------------
    def media_path(self) -> Path:
        m = self.media
        if not m:
            raise StudioError("no_media", "This project has no footage yet.", "Import a video first.")
        for cand in (m.get("copied") and self.root / m["copied"], self.root / m["relative"] if m.get("relative") else None,
                     Path(m["path"])):
            if cand and Path(cand).exists():
                return Path(cand).resolve()
        raise StudioError("media_missing", f"The footage “{Path(m['path']).name}” was not found.",
                          "Use Relink footage to point to its new location.", {"path": m["path"]})

    def relink(self, new_path: Path) -> bool:
        """Point the project at a moved file. Returns True if it is the same footage."""
        new_path = Path(new_path)
        fp = fingerprint(new_path if new_path.is_file() else sorted(new_path.iterdir())[0])
        same = fp["value"] == self.media["fingerprint"]["value"]
        self.media["path"] = str(new_path)
        self.media["relative"] = _relative(new_path, self.root)
        self.media["copied"] = None
        self.media["fingerprint"] = fp
        self.save()
        return same

    # --- cache keys --------------------------------------------------------
    def stage_key(self, stage: str, settings: dict) -> str:
        """Identity of a result: the source content, the frame range and everything that shapes the output."""
        return stable_hash({"stage": stage, "source": self.media["fingerprint"]["value"], "range": self.frame_range,
                            "settings": settings})


def _relative(p: Path, root: Path) -> str | None:
    import os
    try:
        rel = os.path.relpath(p, root)
    except ValueError:  # another drive
        return None
    return rel if rel.count("..") <= 3 else None


# --- recent projects -------------------------------------------------------
def recent_projects() -> list[dict]:
    items = read_json(app_home() / "recent.json", []) or []
    return [dict(i, exists=Path(i["path"], PROJECT_FILE).exists()) for i in items if isinstance(i, dict) and "path" in i]


def remember_recent(p: Project) -> None:
    items = [i for i in recent_projects() if Path(i["path"]) != p.root]
    items.insert(0, {"path": str(p.root), "name": p.name, "opened": time.time()})
    write_json(app_home() / "recent.json", [{k: v for k, v in i.items() if k != "exists"} for i in items[:20]])


def forget_recent(path: str) -> None:
    items = [i for i in recent_projects() if i["path"] != path]
    write_json(app_home() / "recent.json", [{k: v for k, v in i.items() if k != "exists"} for i in items])
