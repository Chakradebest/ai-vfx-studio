"""Editing proxies and thumbnails. A proxy has exactly the same frame numbers as its source."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np

from studio.core.errors import Cancelled, StudioError
from studio.media.ffmpeg import has_encoder, popen, tool
from studio.media.stream import FrameStream, fit_size


def make_proxy(info: dict, pts: np.ndarray, out: Path, long_side: int = 1280,
               progress: Callable[[float], None] = lambda f: None, cancelled: Callable[[], bool] = lambda: False) -> dict:
    w, h = fit_size(info["width"], info["height"], long_side)
    enc = "h264_nvenc" if has_encoder("h264_nvenc") else "libx264"
    quality = ["-preset", "p2", "-cq", "23"] if enc == "h264_nvenc" else ["-preset", "veryfast", "-crf", "22"]
    tmp = out.with_name(out.stem + ".partial.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Constant 25 fps inside the proxy: frame numbers, not times, are what link it to the source.
    p = popen([tool("ffmpeg"), "-y", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
               "-r", "25", "-i", "pipe:0", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
               "-c:v", enc, *quality, "-g", "8", "-bf", "0", "-colorspace", "bt709", "-color_primaries", "bt709",
               "-color_trc", "bt709", str(tmp)], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    s = FrameStream(info, pts, 0, len(pts) - 1, size=(w, h), pix="rgb24")
    n = 0
    try:
        for n, (_, img) in enumerate(s, 1):
            if cancelled():
                raise Cancelled
            p.stdin.write(img.data)
            if n % 10 == 0:
                progress(n / len(s))
        p.stdin.close()
        err = p.stderr.read()
        if p.wait() != 0:
            raise StudioError("proxy_failed", "The proxy could not be written.", "Check free disk space.",
                              {"ffmpeg": err.decode(errors="replace")[-400:]})
    except BaseException:
        s.close()
        if p.poll() is None:
            p.kill()
        p.wait()
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(out)
    return {"path": out.name, "width": w, "height": h, "frames": n, "encoder": enc, "decoder": s.decoder}
