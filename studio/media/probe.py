"""Read media metadata and build the frame index.

A frame number in the studio is always the position of the frame in presentation order, starting at 0.
The index stores the real presentation time of every frame, so variable frame rate footage keeps its timing.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import numpy as np

from studio.core.errors import StudioError
from studio.media.ffmpeg import run, tool
from studio.storage.files import fingerprint

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".m4v", ".avi", ".mxf", ".webm", ".mts", ".m2ts"}
IMAGE_EXT = {".png", ".exr", ".jpg", ".jpeg", ".tif", ".tiff"}


def _frac(text: str | None) -> Fraction | None:
    try:
        f = Fraction(text)
        return f if f > 0 else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def sequence_files(path: Path) -> list[Path]:
    """All numbered siblings of an image, or the numbered images in a folder, in numeric order."""
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    files = [f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXT and re.search(r"\d+$", f.stem)]
    if path.is_file():
        m = re.match(r"(.*?)(\d+)$", path.stem)
        if not m:
            raise StudioError("not_a_sequence", "This image has no frame number in its name.",
                              "Name the images like shot_0001.png, shot_0002.png.")
        files = [f for f in files if re.sub(r"\d+$", "", f.stem) == m.group(1) and f.suffix.lower() == path.suffix.lower()]
    else:
        groups: dict[tuple, list[Path]] = {}
        for f in files:
            groups.setdefault((re.sub(r"\d+$", "", f.stem), f.suffix.lower()), []).append(f)
        files = max(groups.values(), key=len) if groups else []
    files.sort(key=lambda f: int(re.search(r"\d+$", f.stem).group()))
    if len(files) < 2:
        raise StudioError("not_a_sequence", "Fewer than two numbered images were found.",
                          "Choose a folder with images named like shot_0001.png.")
    return files


def probe(path: Path, sequence_fps: float = 24.0) -> dict:
    path = Path(path)
    if not path.exists():
        raise StudioError("media_missing", f"“{path.name}” was not found.")
    if path.is_dir() or path.suffix.lower() in IMAGE_EXT:
        return _probe_sequence(path, sequence_fps)
    r = run([tool("ffprobe"), "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)])
    try:
        info = json.loads(r.stdout or b"{}")
    except ValueError:
        info = {}
    streams = [s for s in info.get("streams", [])
               if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")]
    if not streams:
        raise StudioError("media_unreadable", f"“{path.name}” has no video that FFmpeg can read.",
                          "Convert it to MP4, MOV or MKV and try again.",
                          {"ffprobe": r.stderr.decode(errors="replace")[-400:]})
    s = streams[0]
    fmt = info.get("format", {})
    rot = 0
    for sd in s.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(round(-float(sd["rotation"]) / 90.0)) * 90 % 360  # clockwise turn needed for display
    w, h = int(s["width"]), int(s["height"])
    dw, dh = (h, w) if rot in (90, 270) else (w, h)
    fps = _frac(s.get("avg_frame_rate")) or _frac(s.get("r_frame_rate")) or Fraction(24)
    tags = {**{k.lower(): v for k, v in fmt.get("tags", {}).items()}, **{k.lower(): v for k, v in s.get("tags", {}).items()}}
    timecode = next((x["tags"]["timecode"] for x in info.get("streams", []) if "timecode" in x.get("tags", {})),
                    tags.get("timecode"))
    sar = _frac((s.get("sample_aspect_ratio") or "1:1").replace(":", "/")) or Fraction(1)
    return {
        "kind": "video", "path": str(path), "stream_index": s["index"],
        "coded_width": w, "coded_height": h, "width": dw, "height": dh, "rotation": rot,
        "fps_num": fps.numerator, "fps_den": fps.denominator, "fps": float(fps),
        "nominal_fps": float(_frac(s.get("r_frame_rate")) or fps),
        "frame_count": int(s.get("nb_frames") or 0), "duration": float(s.get("duration") or fmt.get("duration") or 0),
        "start_time": float(fmt.get("start_time") or 0), "time_base": s.get("time_base"),
        "codec": s.get("codec_name"), "profile": s.get("profile"), "pix_fmt": s.get("pix_fmt"),
        "bit_rate": int(fmt.get("bit_rate") or 0), "container": fmt.get("format_name"),
        "color": {k: s.get(v) for k, v in (("space", "color_space"), ("primaries", "color_primaries"),
                                            ("transfer", "color_transfer"), ("range", "color_range"))},
        "pixel_aspect": float(sar), "timecode": timecode, **_camera_tags(tags),
        "size": path.stat().st_size, "fingerprint": fingerprint(path), "vfr": None,
    }


def _camera_tags(tags: dict) -> dict:
    """Camera and lens facts, only when the file states them."""
    out = {"camera_make": None, "camera_model": None, "lens_model": None, "focal_mm": None, "focal_35mm": None}
    for k, v in tags.items():
        k = k.replace("com.apple.quicktime.", "")
        if k in ("make", "com.android.manufacturer"):
            out["camera_make"] = v
        elif k in ("model", "com.android.model"):
            out["camera_model"] = v
        elif "lens_model" in k or k == "lensmodel":
            out["lens_model"] = v
        elif "focal" in k and "35mm" in k:
            m = re.search(r"[\d.]+", str(v))
            out["focal_35mm"] = float(m.group()) if m else None
        elif "focal" in k and "length" in k:
            m = re.search(r"[\d.]+", str(v))
            out["focal_mm"] = float(m.group()) if m else None
    return out


def _probe_sequence(path: Path, fps: float) -> dict:
    from studio.media.images import read_image
    files = sequence_files(path)
    img = read_image(files[0])
    f = Fraction(fps).limit_denominator(1001)
    nums = [int(re.search(r"\d+$", x.stem).group()) for x in files]
    fp = fingerprint(files[0])
    fp["value"] = fp["value"][:32] + fingerprint(files[-1])["value"][:32] + str(len(files))
    return {
        "kind": "sequence", "path": str(files[0]), "width": img.shape[1], "height": img.shape[0],
        "coded_width": img.shape[1], "coded_height": img.shape[0], "rotation": 0,
        "fps_num": f.numerator, "fps_den": f.denominator, "fps": float(f), "nominal_fps": float(f),
        "frame_count": len(files), "duration": len(files) / float(f), "start_time": 0.0, "time_base": None,
        "codec": files[0].suffix[1:].lower(), "profile": None, "pix_fmt": None, "bit_rate": 0, "container": "images",
        "color": {}, "pixel_aspect": 1.0, "timecode": None, "camera_make": None, "camera_model": None,
        "lens_model": None, "focal_mm": None, "focal_35mm": None, "size": sum(x.stat().st_size for x in files),
        "fingerprint": fp, "vfr": False, "missing_numbers": (nums[-1] - nums[0] + 1) - len(nums),
    }


def build_index(info: dict, progress: Callable[[float], None] | None = None,
                cancelled: Callable[[], bool] | None = None) -> dict:
    """Read packet timestamps (no decoding) and return arrays ``pts`` in seconds and ``key`` flags."""
    if info["kind"] == "sequence":
        n = info["frame_count"]
        return {"pts": np.arange(n) * info["fps_den"] / info["fps_num"], "key": np.ones(n, bool)}
    import av

    from studio.core.errors import Cancelled
    pts, key = [], []
    with av.open(info["path"]) as c:
        st = c.streams[info["stream_index"]]
        tb = float(st.time_base)
        total = info["duration"] or 1
        for i, p in enumerate(c.demux(st)):
            if p.pts is None or p.is_discard:
                continue
            pts.append(p.pts * tb)
            key.append(p.is_keyframe)
            if i % 2000 == 0:
                if cancelled and cancelled():
                    raise Cancelled
                if progress:
                    progress(min(1.0, pts[-1] / total))
    if not pts:
        raise StudioError("media_empty", "The video contains no readable frames.")
    order = np.argsort(pts, kind="stable")
    return {"pts": np.asarray(pts)[order], "key": np.asarray(key)[order]}


def apply_index(info: dict, index: dict) -> dict:
    """Update metadata with what the index proves: true frame count, frame rate and variability."""
    info = dict(info)
    pts = index["pts"]
    info["frame_count"] = len(pts)
    if info["kind"] == "video" and len(pts) > 2:
        d = np.diff(pts)
        med = float(np.median(d))
        # Container time bases round timestamps (Matroska uses 1 ms), so allow that much jitter.
        tol = max(0.02 * med, 0.0011)
        info["vfr"] = bool(np.mean(np.abs(d - med) > tol) > 0.001)
        info["duration"] = float(pts[-1] - pts[0] + med)
    elif info["vfr"] is None:
        info["vfr"] = False
    return info
