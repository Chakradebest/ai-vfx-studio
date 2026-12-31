"""Runs the AI models with ONNX Runtime: on any graphics card through DirectML (Windows) or WebGPU (macOS, Linux), otherwise on the CPU.

A graphics card is only used after it has proven itself: the first time a model runs on a new card or driver, its answer and its speed
are compared with the CPU. The verdict is stored, so later starts are quick.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

from studio.storage.files import app_home, read_json, write_json

log = logging.getLogger("studio.worker")
GPU = {"DmlExecutionProvider": {"performance_preference": "high_performance"}, "WebGpuExecutionProvider": {"powerPreference": "high-performance"}}


def provider() -> str | None:
    """The graphics card interface of this build, or None."""
    if os.environ.get("VFX_STUDIO_AI", "") == "cpu":
        return None
    import onnxruntime as ort
    return next((p for p in GPU if p in ort.get_available_providers()), None)


def available() -> bool:
    try:
        import onnxruntime  # noqa: F401
        return True
    except ImportError as e:
        log.error("ONNX Runtime does not start: %s", e)
        return False


def describe() -> dict:
    """What AI jobs will run on, for people."""
    if not available():
        return {"ready": False, "gpu": False, "name": "nothing. The AI engine does not start", "checks": {}}
    p, seen = provider(), _verdicts()
    off = [k for k, v in seen.items() if not v["gpu"]]
    name = {"DmlExecutionProvider": "graphics card, through DirectML", "WebGpuExecutionProvider": "graphics card, through WebGPU"}.get(p, "processor")
    if p and seen and len(off) == len(seen):
        name = "processor, because the graphics card was slower or gave wrong results"
    return {"ready": True, "gpu": p is not None and (not seen or len(off) < len(seen)), "name": name,
            "checks": {k.split("/")[0]: ("" if v["gpu"] else "processor. ") + v["note"] for k, v in seen.items()}}


def threads() -> int:
    """Leaves some cores to the rest of the computer."""
    n = os.cpu_count() or 4
    return max(2, min(12, n // 2 if n > 6 else n - 1))


def _key() -> str:
    import onnxruntime as ort

    from studio.gpu.monitor import hardware
    h = hardware()
    return hashlib.sha256(json.dumps([ort.__version__, provider(), h["gpu"], h["driver"], sys.platform]).encode()).hexdigest()[:12]


def _file() -> Path:
    return app_home() / "gpu-check.json"


def _verdicts() -> dict:
    try:
        d = read_json(_file(), {}) or {}
        return d["models"] if d.get("key") == _key() else {}
    except (OSError, ValueError, KeyError):
        return {}


_open_models: dict = {}
_opening = threading.Lock()


class Graph:
    """One model file. Results named in ``keep`` stay on the graphics card and can be given to the next call as they are."""

    def __init__(self, path: Path, sizes: dict[str, int] | None = None, gpu: bool = True):
        import onnxruntime as ort
        self.ort, self.path, self.sizes = ort, Path(path), sizes or {}
        self.gpu = provider() if gpu else None
        self.s = self._open(self.gpu)
        self.inputs = {i.name: i for i in self.s.get_inputs()}
        self.outputs = [o.name for o in self.s.get_outputs()]
        self.device = "dml" if self.gpu == "DmlExecutionProvider" else "cpu"

    def _open(self, p: str | None):
        """A model that is open on the graphics card stays open until the program ends, and everybody shares it.

        Closing one while results of another are still on the card can crash the driver, and opening one again takes seconds.
        """
        if p is None:
            return self._new(p)
        key = str(self.path), tuple(sorted(self.sizes.items())), p
        with _opening:
            if key not in _open_models:
                _open_models[key] = self._new(p)
            return _open_models[key]

    def _new(self, p: str | None):
        o = self.ort.SessionOptions()
        o.log_severity_level = 3
        for k, v in self.sizes.items():
            o.add_free_dimension_override_by_name(k, v)
        if p == "DmlExecutionProvider":
            o.enable_mem_pattern = False
        # On the processor every open model would keep the most memory it ever used, together 7 GB after building a scene.
        # The prompt model runs hundreds of times in small steps: there it is little, and twice as fast.
        if p is None and self.path.stem != "prompt":
            o.enable_cpu_mem_arena = o.enable_mem_pattern = False
        o.intra_op_num_threads = threads() if p is None else 2
        # Idle threads must not spin: they would take the processor from decoding and from the rest of the computer.
        o.add_session_config_entry("session.intra_op.allow_spinning", "0" if p else "1")
        return self.ort.InferenceSession(str(self.path), o, providers=[*([(p, GPU[p])] if p else []), "CPUExecutionProvider"])

    def __call__(self, keep: tuple[str, ...] = (), **feeds) -> dict:
        feeds = {k: v for k, v in feeds.items() if k in self.inputs}
        if self.device == "cpu" or (not keep and all(isinstance(v, np.ndarray) for v in feeds.values())):
            r = self.s.run(None, {k: np.asarray(v) for k, v in feeds.items()})
            return dict(zip(self.outputs, r))
        b = self.s.io_binding()
        for k, v in feeds.items():
            if isinstance(v, np.ndarray):
                b.bind_cpu_input(k, np.ascontiguousarray(v))
            else:
                b.bind_ortvalue_input(k, v)
        for o in self.outputs:
            b.bind_output(o, self.device if o in keep else "cpu")
        self.s.run_with_iobinding(b)
        return {o: v if o in keep else v.numpy() for o, v in zip(self.outputs, b.get_outputs())}


def trusted(name: str, path: Path, sizes: dict[str, int] | None, probe: dict, close: float = 0.08) -> Graph:
    """A graph on the graphics card if that is right and faster than the CPU, otherwise on the CPU."""
    p = provider()
    if p is None:
        return Graph(path, sizes, gpu=False)
    known = _verdicts()
    mark = known.get(name, {})
    if mark.get("size") == Path(path).stat().st_size:
        return Graph(path, sizes, gpu=mark["gpu"])
    ok, note = False, ""
    g = None
    try:
        g = Graph(path, sizes)
        g(**probe)
        t = time.perf_counter()
        a = g(**probe)
        fast = time.perf_counter() - t
    except Exception as e:  # a driver can fail in many ways; every one of them means: use the CPU
        note = f"failed: {type(e).__name__}: {e}"
        c = Graph(path, sizes, gpu=False)
    else:
        c = Graph(path, sizes, gpu=False)
        c(**probe)
        t = time.perf_counter()
        b = c(**probe)
        slow = time.perf_counter() - t
        off = max(float(np.abs(a[k].astype(np.float64) - b[k]).mean() / (np.abs(b[k]).mean() + 1e-6)) if np.isfinite(a[k]).all() else np.inf for k in g.outputs)
        ok = off < close and fast < slow
        note = f"{1000 * fast:.0f} ms, CPU {1000 * slow:.0f} ms, difference {100 * off:.2f}%"
    log.info("GPU check of %s on %s: %s, %s", name, p, "used" if ok else "not used", note)
    write_json(_file(), {"key": _key(), "models": {**known, name: {"gpu": ok, "size": Path(path).stat().st_size, "note": note}}})
    return g if ok else c
