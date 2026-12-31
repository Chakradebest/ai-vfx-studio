"""Application state shared by all workspaces: the project, the current frame, results and the running job."""

from __future__ import annotations

import copy
import json
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

from studio.compositing.matte import MaskFiles
from studio.core.errors import StudioError
from studio.jobs.services import activate_solve, apply_result, keep_alignment
from studio.storage.project import Project, remember_recent
from studio.tracking.solver import Solve
from studio.tracking.store import TrackStore

JOB_TITLES = {"import_media": "Importing footage", "make_proxy": "Making proxy", "track": "Tracking", "solve": "Track and solve",
              "track_point": "Tracking point", "mask_predict": "Selecting object", "mask_suggest": "Finding objects",
              "mask_propagate": "Propagating mask", "depth": "Estimating depth", "align_depth": "Aligning depth", "export": "Exporting",
              "download_model": "Downloading model", "build_scene": "Building scene", "mask_object": "Outlining object", "track_move": "Following a moving thing", "track_shots": "Tracking every shot", "correct_scene": "Correcting the scene",
              "install_addon": "Installing the Blender add-on", "benchmark": "Benchmark", "auto": "Automatic setup"}


class Worker(QObject):
    """Runs jobs in a separate process, one at a time."""

    event = Signal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.proc: QProcess | None = None
        self.job: dict | None = None
        self._buf = b""
        self._kill = QTimer(self, singleShot=True, interval=15000, timeout=self._force)

    def _start(self) -> None:
        self.proc = p = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        p.setProcessEnvironment(env)
        p.setWorkingDirectory(str(Path(__file__).resolve().parents[2]))
        p.readyReadStandardOutput.connect(self._read)
        p.readyReadStandardError.connect(lambda: p.readAllStandardError())
        p.finished.connect(self._ended)
        p.errorOccurred.connect(lambda e: self._ended() if e == QProcess.FailedToStart else None)
        self._buf = b""
        if getattr(sys, "frozen", False):
            p.start(sys.executable, ["--worker"])
        else:
            p.start(sys.executable, ["-m", "studio.jobs.worker"])

    def run(self, job: str, project: Path | None, params: dict) -> None:
        if self.job:
            raise StudioError("busy", "Another job is running.", "Wait for it to finish or cancel it.")
        if self.proc is None or self.proc.state() == QProcess.NotRunning:
            self._start()
        self.job = {"id": uuid.uuid4().hex, "job": job, "started": time.time()}
        self._send({"id": self.job["id"], "job": job, "project": str(project) if project else None, "params": params})

    def _send(self, m: dict) -> None:
        self.proc.write((json.dumps(m) + "\n").encode())

    def cancel(self) -> None:
        if self.job and not self.job.get("cancelling"):
            self.job["cancelling"] = True
            self._send({"cancel": self.job["id"]})
            self._kill.start()

    def _force(self) -> None:
        if self.job and self.proc:
            self.proc.kill()

    def _read(self) -> None:
        self._buf += bytes(self.proc.readAllStandardOutput())
        *lines, self._buf = self._buf.split(b"\n")
        for ln in lines:
            try:
                e = json.loads(ln)
            except ValueError:
                continue
            if self.job and e.get("id") == self.job["id"]:
                e["job"] = self.job["job"]
                if e["type"] in ("result", "error", "cancelled"):
                    e["elapsed"] = time.time() - self.job["started"]
                    self.job = None
                    self._kill.stop()
                self.event.emit(e)

    def _ended(self, *_) -> None:
        job, self.job = self.job, None
        self._kill.stop()
        self.proc = None
        if job:
            kind = {"type": "cancelled"} if job.get("cancelling") else {
                "type": "error", "code": "worker_crash", "message": "The processing engine stopped unexpectedly.",
                "hint": "Finished work was kept. Try again, or choose a lower quality preset."}
            self.event.emit({**kind, "job": job["job"], "elapsed": time.time() - job["started"]})

    def shutdown(self) -> None:
        if self.proc and self.proc.state() != QProcess.NotRunning:
            self.job = None
            self._send({"quit": True})
            if not self.proc.waitForFinished(1500):
                self.proc.kill()
                self.proc.waitForFinished(1000)


class Studio(QObject):
    projectChanged = Signal()
    mediaChanged = Signal()
    frameChanged = Signal(int)
    rangeChanged = Signal()
    solveChanged = Signal()
    layersChanged = Signal()
    masksChanged = Signal(str)
    depthChanged = Signal()
    selectionChanged = Signal()
    modelChanged = Signal()
    toolChanged = Signal(str)
    jobChanged = Signal(object)
    jobFinished = Signal(str, dict)
    notice = Signal(str, str, str)

    def __init__(self):
        super().__init__()
        self.project: Project | None = None
        self.pts: np.ndarray | None = None
        self.frame = 0
        self.tool = "none"
        self.solve: Solve | None = None
        self.tracks: TrackStore | None = None
        self.layer_id: str | None = None
        self.selected: set[int] = set()
        self.preview: dict | None = None
        self.suggestions: list[dict] = []
        self.progress: dict | None = None
        self.history: list[dict] = []
        self._undo: list = []
        self._redo: list = []
        self.worker = Worker(self)
        self.worker.event.connect(self._event)

    # --- project -----------------------------------------------------------
    def _claim(self, p: Project | None) -> None:
        """Say that a window has this project open, so that Blender does not change it at the same time."""
        import os
        for q, on in ((self.project, False), (p, True)):
            if q is not None:
                try:
                    if on:
                        (q.root / ".open").write_text(str(os.getpid()))
                    else:
                        (q.root / ".open").unlink(missing_ok=True)
                except OSError:  # a folder that cannot be written to
                    pass

    def set_project(self, p: Project | None) -> None:
        self._claim(p)
        self.project = p
        self.frame, self.tool, self.selected, self.preview, self.suggestions = 0, "none", set(), None, []
        self._undo, self._redo = [], []
        self.layer_id = p.data["layers"][0]["id"] if p and p.data["layers"] else None
        self._load_media()
        self._load_results()
        if p:
            remember_recent(p)
            self.frame = p.frame_range[0] if p.media else 0
        self.projectChanged.emit()
        self.mediaChanged.emit()
        self.solveChanged.emit()
        self.layersChanged.emit()
        self.depthChanged.emit()
        self.modelChanged.emit()

    def _load_media(self) -> None:
        self.pts = None
        if self.project and self.project.media:
            f = self.project.path("media", "index.npz")
            if f.exists():
                with np.load(f) as z:
                    self.pts = z["pts"]

    def _load_results(self) -> None:
        self.solve = self.tracks = None
        if not self.project:
            return
        from studio.motion.move import adopt_layers
        if adopt_layers(self.project):  # added from Blender
            self.project.save()
        d = self.project.data
        if d["active_solve"]:
            try:
                self.solve = Solve(self.project.solve_dir(d["active_solve"]))
            except StudioError as e:
                self.notice.emit("error", e.message, e.hint)
        key = self.solve.meta.get("track_key") if self.solve else d.get("tracks")
        if key and TrackStore.exists(self.project.path("cache", "track", key)):
            self.tracks = TrackStore(self.project.path("cache", "track", key))

    @property
    def moves(self) -> list[dict]:
        """Things that move by themselves, measured with the active solve."""
        from studio.motion.move import moves
        return moves(self.project, self.project.data["active_solve"]) if self.project and self.project.data["active_solve"] else []

    def look_for_moves(self) -> None:
        """Blender can add moving things while this window is open."""
        from studio.motion.move import adopt_layers
        if self.project and not self.busy and adopt_layers(self.project):
            self.save()
            self.layersChanged.emit()
            self.modelChanged.emit()

    def media_ok(self) -> bool:
        if not (self.project and self.project.media and self.pts is not None):
            return False
        try:
            self.project.media_path()
            return True
        except StudioError:
            return False

    def save(self) -> None:
        if self.project:
            keep_alignment(self.project)
            try:
                self.project.save()
            except OSError as e:
                self.notice.emit("error", "The project could not be saved.", str(e))

    # --- undo --------------------------------------------------------------
    _UNDOABLE = ("exclude_regions", "track_edits", "alignment", "scene", "layers", "range", "camera")
    # Corrections of the scene are not here: they change the model on disk, and Build scene starts anew.

    def checkpoint(self) -> None:
        """Remember editable project data before a change."""
        if self.project:
            self._push(("data", {k: copy.deepcopy(self.project.data[k]) for k in self._UNDOABLE}))

    def checkpoint_mask(self, layer: str, frame: int) -> None:
        f = MaskFiles(self.project, layer).key_path(frame)
        self._push(("mask", layer, frame, f.read_bytes() if f.exists() else None))

    def _push(self, item) -> None:
        self._undo.append(item)
        del self._undo[:-60]
        self._redo.clear()

    def undo(self) -> None:
        self._swap(self._undo, self._redo)

    def redo(self) -> None:
        self._swap(self._redo, self._undo)

    def _swap(self, a: list, b: list) -> None:
        if not a or not self.project:
            return
        it = a.pop()
        if it[0] == "data":
            b.append(("data", {k: copy.deepcopy(self.project.data[k]) for k in self._UNDOABLE}))
            self.project.data.update(it[1])
            if self.layer_id not in [x["id"] for x in self.project.data["layers"]]:
                self.layer_id = next((x["id"] for x in self.project.data["layers"]), None)
            self.save()
            self.rangeChanged.emit(), self.layersChanged.emit(), self.solveChanged.emit()
        else:
            _, layer, frame, data = it
            f = MaskFiles(self.project, layer).key_path(frame)
            b.append(("mask", layer, frame, f.read_bytes() if f.exists() else None))
            if data is None:
                f.unlink(missing_ok=True)
            else:
                f.write_bytes(data)
            self.set_frame(frame)
            self._refresh_keys(layer)
            self.masksChanged.emit(layer)

    def _refresh_keys(self, layer: str) -> None:
        if layer in [x["id"] for x in self.project.data["layers"]]:
            x = self.project.layer(layer)
            x.keyframes = MaskFiles(self.project, layer).keys()
            self.project.put_layer(x)
            self.save()

    # --- frame, tool, selection ---------------------------------------------
    @property
    def frame_count(self) -> int:
        return len(self.pts) if self.pts is not None else 0

    def set_frame(self, n: int) -> None:
        if not self.frame_count:
            return
        n = int(min(max(n, 0), self.frame_count - 1))
        if n != self.frame:
            self.frame = n
            if self.preview and self.preview["frame"] != n:
                self.preview = None
            if self.suggestions:
                self.suggestions = []
                self.layersChanged.emit()
            self.frameChanged.emit(n)

    def set_range(self, a: int, b: int) -> None:
        self.checkpoint()
        self.project.data["range"] = [int(min(a, b)), int(max(a, b))]
        self.save()
        self.rangeChanged.emit()

    def set_tool(self, t: str) -> None:
        if t != self.tool:
            self.tool = t
            self.toolChanged.emit(t)

    def select(self, ids, add: bool = False) -> None:
        ids = {int(i) for i in ids}
        self.selected = (self.selected ^ ids) if add else ids
        self.selectionChanged.emit()

    @property
    def layer(self):
        if self.project and self.layer_id:
            try:
                return self.project.layer(self.layer_id)
            except StudioError:
                self.layer_id = None
        return None

    def set_layer(self, lid: str | None) -> None:
        if lid != self.layer_id:
            self.layer_id, self.preview = lid, None
            self.layersChanged.emit()

    # --- masks -------------------------------------------------------------
    def commit_mask(self, frame: int, mask: np.ndarray, engine: str | None = None) -> None:
        """Store an approved mask as a key frame of the current layer."""
        self.checkpoint_mask(self.layer_id, frame)
        MaskFiles(self.project, self.layer_id).write(frame, mask, key=True)
        if engine:
            x = self.layer
            x.engine = engine
            self.project.put_layer(x)
        self._refresh_keys(self.layer_id)
        self.preview = None
        self.masksChanged.emit(self.layer_id)

    # --- solves ------------------------------------------------------------
    def use_solve(self, sid: str) -> None:
        activate_solve(self.project, sid)
        self.save()
        self._load_results()
        self.selected = set()
        self.solveChanged.emit()
        self.depthChanged.emit()

    def set_alignment(self, m: np.ndarray, metric: bool | None = None, note: str | None = None, floor: bool | None = None) -> None:
        self.checkpoint()
        self.project.data["alignment"] = np.asarray(m).tolist()
        if metric is not None:
            self.project.data["scene"]["metric"] = metric
        if note is not None:
            self.project.data["scene"]["scale_note"] = note
        if floor is not None:
            self.project.data["scene"]["floor"] = floor
        self.save()
        self.solveChanged.emit()

    @property
    def alignment(self) -> np.ndarray:
        a = self.project.data["alignment"] if self.project else None
        return np.array(a) if a else np.eye(4)

    # --- jobs --------------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self.worker.job is not None

    def run(self, job: str, params: dict | None = None) -> bool:
        if self.busy:
            self.notice.emit("warning", "Another job is running.", "Wait for it to finish or cancel it.")
            return False
        self.save()
        self.progress = {"job": job, "stage": "Starting", "fraction": None, "message": "", "started": time.time()}
        self.worker.run(job, self.project.root if self.project else None, params or {})
        self.jobChanged.emit(self.progress)
        return True

    def cancel(self) -> None:
        self.worker.cancel()
        if self.progress:
            self.progress["stage"] = "Stopping"
            self.jobChanged.emit(self.progress)

    def _event(self, e: dict) -> None:
        kind, job = e["type"], e["job"]
        if kind == "progress" and self.progress:
            self.progress.update(stage=e["stage"], fraction=e["fraction"], message=e["message"])
            self.jobChanged.emit(self.progress)
            return
        if kind == "warning":
            self.notice.emit("warning", e["message"], e.get("hint", ""))
            return
        if kind not in ("result", "error", "cancelled"):
            return
        self.progress = None
        self.history.insert(0, {"job": job, "status": kind, "seconds": e.get("elapsed", 0), "timings": e.get("timings", {}),
                                "message": e.get("message", ""), "hint": e.get("hint", ""), "time": time.time()})
        del self.history[60:]
        if kind == "result":
            self._apply(job, e["result"])
        elif kind == "error":
            self.notice.emit("error", e["message"], e.get("hint", ""))
        else:
            self.notice.emit("info", f"{JOB_TITLES[job]} was cancelled.", "Finished frames are kept, so it continues from there next time.")
        self.jobChanged.emit(None)
        self.jobFinished.emit(job, e)

    def _apply(self, job: str, r: dict) -> None:
        if self.project:
            apply_result(self.project, r)
        if "media" in r:
            self._load_media()
            self.frame = 0
            self._load_results()
            self.mediaChanged.emit()
            self.solveChanged.emit()
        if "proxy" in r:
            self.mediaChanged.emit()
        if "solve" in r or "tracks" in r:
            self._load_results()
            self.selected = set()
            self.solveChanged.emit()
        if "point" in r:
            self.solveChanged.emit()
        if "preview" in r and r["preview"]["layer"] == self.layer_id:
            self.set_frame(r["preview"]["frame"])
            self.preview = r["preview"]
            self.masksChanged.emit(self.layer_id)
        if "suggestions" in r:
            self.suggestions = r["suggestions"]["items"]
            self.layersChanged.emit()
            if not self.suggestions:
                self.notice.emit("info", "No clear objects were found on this frame.", "Click the object yourself.")
        if "layers" in r:
            self.layersChanged.emit()
            for x in r["layers"]:
                self.masksChanged.emit(x["id"])
        if "shots" in r:
            self.rangeChanged.emit()
            self.projectChanged.emit()
        if "move" in r:
            self.layersChanged.emit()
        if ("model" in r and isinstance(r["model"], dict)) or "corrected" in r or "move" in r:
            self.modelChanged.emit()
        if "depth" in r or "solve" in r:
            self.depthChanged.emit()
