"""Sequential frame streaming with hardware decode, on-GPU scaling and a bounded queue.

Memory use is ``queue_size`` frames at the requested size, no matter how long the clip is.
"""

from __future__ import annotations

import queue
import subprocess
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from studio.core.errors import StudioError
from studio.media.ffmpeg import hw_decoders, popen, tool
from studio.media.images import read_image
from studio.media.probe import sequence_files

_ROT = {0: "", 90: "transpose=clock", 180: "hflip,vflip", 270: "transpose=cclock"}


def fit_size(width: int, height: int, long_side: int | None) -> tuple[int, int]:
    """Even dimensions with the given long side; never enlarges."""
    s = min(1.0, (long_side or 10**9) / max(width, height))
    return max(2, round(width * s / 2) * 2), max(2, round(height * s / 2) * 2)


class FrameStream:
    """Iterate ``(frame_number, image)`` for ``start, start+step, ... <= stop``.

    pix is ``gray`` (H, W), ``rgb24`` (H, W, 3), ``rgb48`` (H, W, 3, uint16) or ``yuv420p`` (H * 3 / 2, W), the planes as they are in the file.
    ``decoder`` afterwards says what actually ran, for example ``cuda`` or ``software``.
    """

    def __init__(self, info: dict, pts: np.ndarray, start: int, stop: int, step: int = 1,
                 size: tuple[int, int] | None = None, pix: str = "gray", hw: str = "auto", queue_size: int = 16):
        self.info, self.pts = info, pts
        self.start, self.stop, self.step = start, min(stop, len(pts) - 1), max(1, step)
        self.size = size or (info["width"], info["height"])
        self.pix = pix
        self.queue_size = queue_size
        self.decoder = "images" if info["kind"] == "sequence" else "software"
        self.wait_seconds = 0.0  # time the consumer waited for decode
        self.fallback_reason = ""
        want = [] if hw == "off" or info["kind"] == "sequence" else list(hw_decoders())
        if hw not in ("auto", "off"):
            want = [h for h in want if h == hw]
        # 4:2:2 and ProRes are not decodable by NVDEC on most GPUs; FFmpeg reports it and we fall back.
        self._candidates = want[:1] + ["software"]
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None

    def __len__(self) -> int:
        return max(0, (self.stop - self.start) // self.step + 1)

    def close(self) -> None:
        self._stop.set()
        if self._proc and self._proc.poll() is None:
            self._proc.kill()

    # --- ffmpeg ------------------------------------------------------------
    def _args(self, hw: str, done: int = 0) -> list[str]:
        """FFmpeg's command line. done frames were already delivered by another decoder."""
        start = self.start + done * self.step
        w, h = self.size
        rot = self.info["rotation"]
        sw, sh = (h, w) if rot in (90, 270) else (w, h)
        native = (sw, sh) == (self.info["coded_width"], self.info["coded_height"])
        a = [tool("ffmpeg"), "-hide_banner", "-nostdin", "-v", "error", "-noautorotate"]
        vf = []
        if self.step > 1:
            vf.append(f"select=not(mod(n\\,{self.step}))")
        ten_bit = self.pix == "rgb48"
        if hw == "cuda":
            a += ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-extra_hw_frames", "4"]
            fmt = "p010le" if ten_bit else "nv12"
            vf += [f"scale_cuda=w={sw}:h={sh}:format={fmt}", "hwdownload", f"format={fmt}"]
        else:
            if hw != "software":
                a += ["-hwaccel", hw]
            if not native:
                vf.append(f"scale={sw}:{sh}:flags=area")
        if _ROT[rot]:
            vf.append(_ROT[rot])
        out = {"gray": "gray", "rgb24": "rgb24", "rgb48": "rgb48le", "yuv420p": "yuv420p"}[self.pix]
        vf.append(f"format={out}")
        dt = float(np.median(np.diff(self.pts[start:start + 50]))) if len(self.pts) > start + 1 else 0.04
        seek = self.pts[start] - self.info["start_time"] - 0.5 * dt
        if start > 0 and seek > 0:
            a += ["-ss", f"{seek:.6f}"]
        a += ["-i", self.info["path"], "-map", f"0:{self.info['stream_index']}", "-an", "-sn", "-dn",
              "-vf", ",".join(vf), "-fps_mode", "passthrough", "-frames:v", str(len(self) - done),
              "-f", "rawvideo", "-pix_fmt", out, "pipe:1"]
        return a

    def _read_ffmpeg(self, out: queue.Queue) -> None:
        w, h = self.size
        h = h * 3 // 2 if self.pix == "yuv420p" else h
        ch, dtype = {"rgb24": (3, np.uint8), "rgb48": (3, np.uint16)}.get(self.pix, (1, np.uint8))
        nbytes = w * h * ch * dtype().itemsize
        shape = (h, w) if ch == 1 else (h, w, ch)
        n = 0
        for hw in self._candidates:
            self.decoder = hw
            self._proc = popen(self._args(hw, n), stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
            err: list[bytes] = []
            t = threading.Thread(target=lambda p=self._proc, e=err: e.append(p.stderr.read()), daemon=True)
            t.start()
            while not self._stop.is_set():
                buf = bytearray(nbytes)
                view, got = memoryview(buf), 0
                while got < nbytes:
                    k = self._proc.stdout.readinto(view[got:])
                    if not k:
                        break
                    got += k
                if got < nbytes:
                    break
                self._put(out, (self.start + n * self.step, np.frombuffer(buf, dtype).reshape(shape)))
                n += 1
            if self._stop.is_set():
                self._proc.kill()
                return
            self._proc.wait()
            t.join(2)
            msg = b"".join(err).decode(errors="replace").strip()
            missing = len(self) - n
            if n and hw != "software" and missing > 0:  # a hardware decoder can stop in the middle; the rest is decoded without it
                self.fallback_reason = msg[-300:] or f"stopped after {n} frames"
                continue
            if n:
                if missing > max(1, 0.002 * len(self)):
                    self._put(out, StudioError(
                        "decode_incomplete", f"Decoding stopped after {n} of {len(self)} frames.",
                        "The file may be damaged. Set the range to end before the damaged part.", {"ffmpeg": msg[-600:]}))
                return
            if hw != "software":
                self.fallback_reason = msg[-300:]
                continue
            self._put(out, StudioError("decode_failed", "The footage could not be decoded.",
                                       "Convert it to H.264, H.265 or ProRes and import it again.", {"ffmpeg": msg[-600:]}))

    def _read_images(self, out: queue.Queue) -> None:
        files = sequence_files(Path(self.info["path"]))
        w, h = self.size

        def load(i: int):
            img = read_image(files[i])
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            if self.pix == "gray":
                img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            elif self.pix == "rgb48":
                img = img.astype(np.uint16) * 257
            return i, img

        nums = range(self.start, self.stop + 1, self.step)
        with ThreadPoolExecutor(8) as ex:
            for k in range(0, len(nums), 8):
                if self._stop.is_set():
                    return
                for item in ex.map(load, nums[k:k + 8]):
                    self._put(out, item)

    def _put(self, q: queue.Queue, item) -> None:
        while not self._stop.is_set():
            try:
                q.put(item, timeout=0.2)
                return
            except queue.Full:
                continue

    def _run(self, q: queue.Queue) -> None:
        try:
            (self._read_images if self.info["kind"] == "sequence" else self._read_ffmpeg)(q)
        except Exception as e:  # handed to the consumer, which raises it
            self._put(q, e)
        finally:
            self._put(q, None)

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        q: queue.Queue = queue.Queue(self.queue_size)
        th = threading.Thread(target=self._run, args=(q,), daemon=True)
        th.start()
        try:
            while True:
                t0 = time.perf_counter()
                item = q.get()
                self.wait_seconds += time.perf_counter() - t0
                if item is None:
                    return
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            self.close()
            th.join(5)
